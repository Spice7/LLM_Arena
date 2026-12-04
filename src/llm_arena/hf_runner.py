"""Gemma 4 + PEFT(LoRA) Model Runner — Hugging Face Transformers 구현.

[일부 검증] 이 모듈은 GPU가 없는 환경에서 작성했다.
사용자 PC(RTX 3060 12GB)에서 확인한 것: Base Model 4-bit 로딩·추론(2026-12-01, 최대 VRAM 약 9.5GB). Adapter 전환은 아직 미검증.

설계
- Base Model은 한 번만 로드하고, PEFT로 여러 Adapter를 같은 모델에 올린 뒤 set_adapter로 전환한다.
- 8GB VRAM에서는 bf16 원본(약 16GB)이 들어가지 않으므로 기본값은 4-bit(bitsandbytes NF4) 로딩이다.
  메모리 적합성은 보장되지 않는다(명세 §5). 부족하면 max_memory로 일부 CPU 오프로딩을 시도한다.
- Thinking Mode는 기본 OFF(enable_thinking=False).

필요 패키지(모두 이 모듈 안에서만 import): torch, transformers(>=5 권장), peft, accelerate, bitsandbytes
"""

from __future__ import annotations

import contextlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
import gc
from typing import Any, Callable, Mapping

from .runner import ContextLengthExceeded, GenerationConfig, GenerationResult, Messages, ModelRunner

DEFAULT_MODEL_ID = "google/gemma-4-E4B-it"

# 모델 카드는 AutoModelForMultimodalLM을 쓴다. transformers 버전에 따라 이름이 다를 수 있어 순서대로 시도한다.
_MODEL_CLASSES = ("AutoModelForMultimodalLM", "AutoModelForImageTextToText", "AutoModelForCausalLM")

# 언어 모델의 attention projection에만 LoRA를 붙이는 정규식(제안). 비전·오디오 인코더 제외 목적.
DEFAULT_LORA_TARGET = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj)$"


@dataclass
class HFRunnerConfig:
    model_id: str = DEFAULT_MODEL_ID
    adapters: dict[str, str | None] = field(default_factory=dict)  # 슬롯 → Adapter 경로(None = Base Model)
    load_in_4bit: bool = True
    compute_dtype: str = "bfloat16"  # RTX 30xx(Ampere)는 bf16 지원
    device_map: Any = "auto"
    max_memory: dict[str, str] | None = None  # 예: {"0": "7GiB", "cpu": "24GiB"}
    model_class: str | None = None
    attn_implementation: str | None = None
    max_input_tokens: int | None = None
    seed: int | None = None
    # LoRA 가중치 정밀도. PEFT는 4-bit Base 위의 LoRA를 float32로 만들어서, 긴 프롬프트에서
    # LoRA 계산이 float32로 돌아 느려진다(1경기 실측: Base 5초 vs Adapter 15초). bf16으로 바꿔 계산한다.
    lora_dtype: str | None = "bfloat16"
    # 층별 임베딩(약 5.25 GiB, 4-bit 양자화 안 됨)을 CPU에 둔다. 긴 경기에서 VRAM이 넘쳐
    # Windows가 일반 RAM을 빌려 쓰며 수십 배 느려지는 문제를 막는다(학습에서 같은 방법으로 해결).
    offload_per_layer_embeddings: bool = True
    generation: GenerationConfig = field(default_factory=GenerationConfig)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HFRunnerConfig":
        data = dict(data)
        gen = GenerationConfig(**data.pop("generation", {}))
        max_memory = data.get("max_memory")
        if max_memory:
            data["max_memory"] = {(int(k) if str(k).isdigit() else k): v for k, v in max_memory.items()}
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown config keys: {unknown}")
        return cls(generation=gen, **data)

    @classmethod
    def from_json(cls, path: str | Path) -> "HFRunnerConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "adapters": dict(self.adapters),
            "load_in_4bit": self.load_in_4bit,
            "compute_dtype": self.compute_dtype,
            "device_map": self.device_map,
            "max_memory": {str(k): v for k, v in (self.max_memory or {}).items()} or None,
            "model_class": self.model_class,
            "max_input_tokens": self.max_input_tokens,
            "seed": self.seed,
            "lora_dtype": self.lora_dtype,
            "offload_per_layer_embeddings": self.offload_per_layer_embeddings,
            "generation": self.generation.to_dict(),
        }


def _load_base(cfg: HFRunnerConfig):
    import torch
    import transformers

    dtype = getattr(torch, cfg.compute_dtype)
    kwargs: dict[str, Any] = {"device_map": cfg.device_map, "dtype": dtype}
    if cfg.max_memory:
        kwargs["max_memory"] = cfg.max_memory
    if cfg.attn_implementation:
        kwargs["attn_implementation"] = cfg.attn_implementation
    if cfg.load_in_4bit:
        kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
            llm_int8_enable_fp32_cpu_offload=bool(cfg.max_memory),
        )

    names = (cfg.model_class,) if cfg.model_class else _MODEL_CLASSES
    errors = []
    for name in names:
        cls = getattr(transformers, name, None)
        if cls is None:
            errors.append(f"{name}: not in this transformers version")
            continue
        try:
            model = cls.from_pretrained(cfg.model_id, **kwargs)
            model.eval()
            return model, name
        except (ValueError, KeyError) as exc:  # 이 클래스가 모델 구조를 지원하지 않음
            errors.append(f"{name}: {exc}")
    raise RuntimeError("could not load base model:\n  " + "\n  ".join(errors))


def _to_chat(messages: Messages, parts: bool = True) -> list[dict[str, Any]]:
    # 멀티모달 processor의 chat template은 content를 파트 목록으로 받는다(토크나이저는 문자열).
    if not parts:
        return [{"role": m["role"], "content": m["content"]} for m in messages]
    return [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in messages]


def _load_processor(model_id: str):
    """AutoProcessor를 우선 쓰고, 이미지·오디오 전처리용 선택 패키지(Pillow 등)가 없어
    실패하면 텍스트 전용 토크나이저로 대체한다. 이 프로젝트는 텍스트만 쓴다."""
    import transformers

    try:
        return transformers.AutoProcessor.from_pretrained(model_id), "processor"
    except (ValueError, ImportError) as exc:
        print(f"[hf_runner] AutoProcessor 로딩 실패 → 텍스트 전용 토크나이저로 대체합니다: {exc}")
        return transformers.AutoTokenizer.from_pretrained(model_id), "tokenizer"


# 이미지·오디오 처리부(합계 약 0.24 GiB)는 GPU에 둔다. 모델의 첫 파라미터가 vision_tower에 있어서
# 이걸 CPU로 옮기면 model.device가 cpu가 되고, generate()가 입력을 CPU로 옮겨 오류가 난다.
OFFLOAD_UNUSED: tuple[str, ...] = ()


def offload_to_cpu(model: Any, torch: Any, log: Callable[[str], None] = print) -> float:
    """학습하지 않는 큰 모듈을 CPU로 옮겨 VRAM을 확보한다. 옮긴 용량(GiB)을 돌려준다.

    - 층별 임베딩(Per-Layer Embedding) 표: 4-bit 양자화가 안 돼 bf16으로 수 GB를 차지한다.
      입력 id로 표를 찾는 연산뿐이라 CPU에서 찾고 결과만 GPU로 보낸다.
    - 이미지·오디오 처리부: 텍스트만 쓰는 이 프로젝트에서는 호출되지 않는다.
    둘 다 학습 대상이 아니므로(동결) 학습 결과에는 영향이 없다.
    """
    gpu = torch.device("cuda:0")
    try:
        from accelerate.hooks import remove_hook_from_module
    except ImportError:  # pragma: no cover
        remove_hook_from_module = None
    moved = 0
    for name, mod in list(model.named_modules()):
        last = name.split(".")[-1]
        is_ple = isinstance(mod, torch.nn.Embedding) and "per_layer" in name and mod.weight.numel() > 50_000_000
        is_unused = last in OFFLOAD_UNUSED
        if not (is_ple or is_unused):
            continue
        params = list(mod.parameters())
        size = sum(p.numel() * p.element_size() for p in params)
        if size == 0 or all(p.device.type == "cpu" for p in params):
            continue
        try:
            if remove_hook_from_module is not None:
                remove_hook_from_module(mod, recurse=True)  # accelerate가 입력을 다시 GPU로 옮기지 않게
            mod.to("cpu")
        except Exception as exc:  # 4-bit 층 등 옮길 수 없는 모듈은 그대로 둔다
            log(f"  CPU 이동 실패(그대로 둠): {name}: {type(exc).__name__}: {exc}")
            continue
        moved += size
        if is_ple:
            mod.register_forward_pre_hook(
                lambda m, args: tuple(a.to("cpu") if torch.is_tensor(a) else a for a in args))
            mod.register_forward_hook(lambda m, args, out: out.to(gpu))
        log(f"  CPU로 이동: {name} ({size / 2**30:.2f} GiB){' [층별 임베딩]' if is_ple else ''}")
    gc.collect()
    torch.cuda.empty_cache()
    return moved / 2**30


def peft_name(slot: str) -> str:
    """PEFT 내부 Adapter 이름. 슬롯 이름 'A'/'B'를 그대로 쓰면 PEFT의 lora_A/lora_B 키와 충돌해
    가중치 일부가 로딩되지 않는다(2026-12-03 실측: 'Found missing adapter keys ... lora_B.A.weight')."""
    return f"arena_{slot.lower()}"


class HFPeftRunner(ModelRunner):
    def __init__(self, cfg: HFRunnerConfig):
        import torch
        import transformers

        self.cfg = cfg
        self.torch = torch
        if cfg.seed is not None:
            transformers.set_seed(cfg.seed)

        t0 = time.perf_counter()
        self.processor, self.processor_kind = _load_processor(cfg.model_id)
        base, self.model_class = _load_base(cfg)
        self.offloaded_gib = 0.0
        if cfg.offload_per_layer_embeddings and torch.cuda.is_available():
            self.offloaded_gib = offload_to_cpu(base, torch, log=lambda m: print(f"[hf_runner]{m}"))
        self.model = base
        self.loaded_adapters: list[str] = []
        self.adapter_check: dict[str, Any] = {}
        paths = {slot: p for slot, p in cfg.adapters.items() if p}
        if paths:
            from peft import PeftModel

            first, *rest = paths.items()
            self.model = PeftModel.from_pretrained(base, first[1], adapter_name=peft_name(first[0]))
            for slot, path in rest:
                self.model.load_adapter(path, adapter_name=peft_name(slot))
            self.model.eval()
            self.loaded_adapters = list(paths)
            if cfg.lora_dtype:
                dtype = getattr(torch, cfg.lora_dtype)
                for name, param in self.model.named_parameters():
                    if "lora_" in name and param.dtype != dtype:
                        param.data = param.data.to(dtype)
            self.adapter_check = self._check_adapters(paths)
        self.load_seconds = time.perf_counter() - t0

    def _check_adapters(self, paths: Mapping[str, str]) -> dict[str, Any]:
        """Adapter마다 LoRA 가중치가 실제로 올라왔는지 확인한다.

        학습된 Adapter는 lora_B가 0이 아니어야 한다. 0이면 학습 효과가 없는 상태(로딩 실패 또는
        학습하지 않은 더미)이므로 경고한다.
        """
        out: dict[str, Any] = {}
        for slot, path in paths.items():
            name = peft_name(slot)
            a_sum = b_sum = 0.0
            n = 0
            for pname, param in self.model.named_parameters():
                if f".{name}." not in pname:
                    continue
                n += 1
                if ".lora_B." in pname:
                    b_sum += float(param.detach().float().abs().sum())
                elif ".lora_A." in pname:
                    a_sum += float(param.detach().float().abs().sum())
            ok = n > 0 and b_sum > 0
            out[slot] = {"path": path, "tensors": n, "lora_A_abs_sum": round(a_sum, 3),
                         "lora_B_abs_sum": round(b_sum, 3), "active": ok}
            if not ok:
                print(f"[hf_runner] 경고: Adapter {slot} ({path})의 lora_B가 0입니다 — 학습 효과 없음"
                      f"(학습 안 한 더미이거나 로딩 실패).")
        return out

    # ------------------------------------------------------------------
    def _device(self):
        try:
            return self.model.device
        except AttributeError:
            return next(self.model.parameters()).device

    def _adapter_context(self, adapter: str | None):
        if adapter is not None and adapter not in self.cfg.adapters:
            raise KeyError(f"unknown adapter slot {adapter!r}; configured: {list(self.cfg.adapters)}")
        use_base = adapter is None or self.cfg.adapters.get(adapter) is None
        if use_base:
            if self.loaded_adapters:
                return self.model.disable_adapter()
            return contextlib.nullcontext()
        self.model.set_adapter(peft_name(adapter))
        return contextlib.nullcontext()

    def generate(self, adapter: str | None, messages: Messages) -> GenerationResult:
        torch = self.torch
        g = self.cfg.generation
        inputs = self.processor.apply_chat_template(
            _to_chat(messages, parts=self.processor_kind == "processor"),
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=g.enable_thinking,
        ).to(self._device())
        input_len = int(inputs["input_ids"].shape[-1])
        if self.cfg.max_input_tokens and input_len > self.cfg.max_input_tokens:
            raise ContextLengthExceeded(f"input {input_len} tokens > max_input_tokens {self.cfg.max_input_tokens}")

        gen_kwargs: dict[str, Any] = {"max_new_tokens": g.max_new_tokens, "do_sample": g.do_sample}
        if g.do_sample:
            gen_kwargs.update(temperature=g.temperature, top_p=g.top_p, top_k=g.top_k)

        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with torch.inference_mode(), self._adapter_context(adapter):
            output = self.model.generate(**inputs, **gen_kwargs)
        latency = time.perf_counter() - start
        new_tokens = output[0][input_len:]
        text = self.processor.decode(new_tokens, skip_special_tokens=True).strip()
        extra: dict[str, Any] = {}
        if cuda:
            extra["vram_peak_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
            del output, inputs
            torch.cuda.empty_cache()  # 캐시가 쌓여 VRAM을 넘지 않도록 응답마다 비운다
        return GenerationResult(
            text=text,
            adapter=adapter,
            input_tokens=input_len,
            output_tokens=int(new_tokens.shape[-1]),
            latency_s=latency,
            extra=extra,
        )

    def describe(self) -> dict[str, Any]:
        return {
            "runner": type(self).__name__,
            "model_class": self.model_class,
            "processor_kind": self.processor_kind,
            "loaded_adapters": list(self.loaded_adapters),
            "adapter_check": self.adapter_check,
            "offloaded_gib": round(self.offloaded_gib, 2),
            **self.cfg.to_dict(),
        }

    def memory_report(self) -> dict[str, Any]:
        torch = self.torch
        if not torch.cuda.is_available():
            return {"cuda": False}
        props = torch.cuda.get_device_properties(0)
        return {
            "cuda": True,
            "device": props.name,
            "total_mb": round(props.total_memory / 2**20, 1),
            "allocated_mb": round(torch.cuda.memory_allocated() / 2**20, 1),
            "reserved_mb": round(torch.cuda.memory_reserved() / 2**20, 1),
            "max_allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        }


def make_dummy_adapters(
    out_dir: str | Path,
    names: list[str],
    *,
    model_id: str = DEFAULT_MODEL_ID,
    load_in_4bit: bool = True,
    rank: int = 8,
    alpha: int = 16,
    target_modules: str | list[str] = DEFAULT_LORA_TARGET,
) -> list[Path]:
    """학습하지 않은 LoRA Adapter를 만든다(Adapter 로딩·전환·메모리 검증용).

    PEFT 기본 초기화는 B 행렬이 0이라서 출력은 Base Model과 같다. 성능 비교용이 아니다.
    """
    from peft import LoraConfig, get_peft_model

    base, _ = _load_base(HFRunnerConfig(model_id=model_id, load_in_4bit=load_in_4bit))

    def config(targets: str | list[str]) -> LoraConfig:
        return LoraConfig(r=rank, lora_alpha=alpha, target_modules=targets, lora_dropout=0.0,
                          bias="none", task_type="CAUSAL_LM")

    try:
        model = get_peft_model(base, config(target_modules), adapter_name=names[0])
    except ValueError:
        # 정규식이 모듈 이름과 맞지 않으면 일반 이름으로 재시도(비전·오디오 인코더에도 붙을 수 있음)
        fallback = ["q_proj", "k_proj", "v_proj", "o_proj"]
        model = get_peft_model(base, config(fallback), adapter_name=names[0])
        target_modules = fallback
    for name in names[1:]:
        model.add_adapter(name, config(target_modules))

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))  # 'default'가 아닌 이름은 out/<name>/ 아래에 저장된다
    paths = [out / n for n in names]
    (out / "DUMMY_ADAPTERS.json").write_text(
        json.dumps({"model_id": model_id, "names": names, "rank": rank, "trained": False,
                    "target_modules": target_modules}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return paths
