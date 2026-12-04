"""성향별 LoRA Adapter 학습 (QLoRA SFT) — 4개 Adapter를 순서대로 학습한다.

설계
- Base Model은 4-bit(NF4)로 올리고 LoRA만 학습한다(QLoRA). Adapter마다 Base를 새로 로드해 서로 섞이지 않게 한다.
- 손실은 assistant 답변 토큰에만 건다(프롬프트 토큰은 학습하지 않음).
- 메모리 절약: gradient checkpointing + 답변 길이만큼만 logits 계산(logits_to_keep).
  어휘가 26만 개라 전체 위치의 logits를 만들면 수 GB가 들기 때문이다.
- 진행 상황은 logs/train/<name>.log 와 logs/train/progress.json 에 계속 기록한다.
- 이미 완료된 Adapter(train_meta.json의 completed=true)는 건너뛴다(중단 후 재실행 가능).

[주의] GPU 없는 환경에서 작성했다. 데이터 인코딩·마스킹 로직은 단위 테스트로 확인했지만,
실제 학습 동작은 사용자 PC에서 처음 실행된다.
"""

from __future__ import annotations

import gc
import json
import math
import random
import time
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

DEFAULT_TARGET = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


@dataclass
class LoraSettings:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: str | list[str] = DEFAULT_TARGET


@dataclass
class TrainRun:
    name: str
    data: str  # train.jsonl / val.jsonl 이 있는 폴더
    out: str  # Adapter 저장 폴더
    init: str | None = None  # 이어서 학습할 기존 Adapter 폴더(없으면 새 LoRA)


@dataclass
class TrainConfig:
    model_id: str = "google/gemma-4-E4B-it"
    load_in_4bit: bool = True
    compute_dtype: str = "bfloat16"
    lora: LoraSettings = field(default_factory=LoraSettings)
    learning_rate: float = 2e-4
    epochs: float = 2.0
    grad_accum: int = 8
    warmup_ratio: float = 0.05
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    max_seq_len: int = 4096
    seed: int = 0
    eval_generate: int = 12  # 학습 후 검증 예시 몇 개로 실제 생성·형식 점검
    max_steps: int | None = None  # 시험용: 지정하면 이만큼만 optimizer step
    max_val: int | None = None  # 시험용: 검증 예시 수 상한
    log_dir: str = "logs/train"
    runs: list[TrainRun] = field(default_factory=list)

    @classmethod
    def from_json(cls, path: str | Path) -> "TrainConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        lora = LoraSettings(**data.pop("lora", {}))
        runs = [TrainRun(**r) for r in data.pop("runs", [])]
        unknown = sorted(set(data) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"unknown train config keys: {unknown}")
        return cls(lora=lora, runs=runs, **data)


# ----------------------------------------------------------------- encoding
def _ids(result: Any) -> list[int]:
    """apply_chat_template / tokenizer 결과에서 input_ids 목록을 꺼낸다(버전별 반환형 차이 흡수)."""
    if hasattr(result, "keys") and "input_ids" in result:
        result = result["input_ids"]
    if hasattr(result, "tolist"):
        result = result.tolist()
    if result and isinstance(result[0], list):
        result = result[0]
    return list(result)


def encode_example(tokenizer: Any, messages: Sequence[dict[str, str]]) -> tuple[list[int], int]:
    """(전체 토큰, 프롬프트 길이)를 돌려준다. 손실은 프롬프트 뒤 토큰(답변 + 턴 종료 표시)에만 건다.

    채팅 템플릿으로 '프롬프트 + 생성 시작 표시' 텍스트와 '전체 대화' 텍스트를 만든 뒤,
    전체가 프롬프트로 시작하면 그 뒷부분(답변과 턴 종료 토큰)을 답변으로 쓴다.
    """
    prompt_msgs = list(messages[:-1])
    answer = messages[-1]["content"]
    kw = {"enable_thinking": False}
    prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True, **kw)
    full_text = tokenizer.apply_chat_template(list(messages), tokenize=False, **kw)
    if full_text.startswith(prompt_text):
        suffix = full_text[len(prompt_text):]
    else:  # 템플릿이 프롬프트 부분을 다르게 그리는 경우: 답변 뒤에 EOS를 붙인다
        suffix = answer + (tokenizer.eos_token or "")
    prompt_ids = _ids(tokenizer(prompt_text, add_special_tokens=False))
    answer_ids = _ids(tokenizer(suffix, add_special_tokens=False))
    if not answer_ids:
        raise ValueError("empty answer after encoding")
    return prompt_ids + answer_ids, len(prompt_ids)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def lr_lambda(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


# ------------------------------------------------------------------ logging
class RunLogger:
    def __init__(self, log_dir: Path, name: str, echo: Callable[[str], None] = print):
        log_dir.mkdir(parents=True, exist_ok=True)
        self.path = log_dir / f"{name}.log"
        self.progress_path = log_dir / "progress.json"
        self.echo = echo

    def __call__(self, msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        self.echo(line)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def progress(self, data: dict[str, Any]) -> None:
        current = {}
        if self.progress_path.exists():
            try:
                current = json.loads(self.progress_path.read_text(encoding="utf-8"))
            except ValueError:
                current = {}
        current.update(data)
        current["updated_at"] = datetime.now().isoformat(timespec="seconds")
        self.progress_path.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")


# ------------------------------------------------------------------ memory
from .hf_runner import OFFLOAD_UNUSED, offload_to_cpu  # noqa: E402,F401  (추론과 같은 구현을 쓴다)


# ------------------------------------------------------------------ training
def _loss_on_answer(model: Any, torch: Any, ids: list[int], prompt_len: int, use_keep: list[bool]) -> Any:
    """답변 토큰에 대한 평균 cross-entropy. 가능하면 답변 길이만큼만 logits를 계산한다."""
    input_ids = torch.tensor([ids], device="cuda:0")
    n_answer = len(ids) - prompt_len
    targets = input_ids[0, prompt_len:]
    if use_keep[0]:
        try:
            out = model(input_ids=input_ids, logits_to_keep=n_answer + 1, use_cache=False)
            logits = out.logits[0, :-1]  # 위치 P-1..P+A-2 → 답변 토큰 A개 예측
            if logits.shape[0] != n_answer:
                raise ValueError("logits_to_keep not honored")
            return torch.nn.functional.cross_entropy(logits.float(), targets)
        except (TypeError, ValueError):
            use_keep[0] = False  # 이 모델은 logits_to_keep를 지원하지 않음 → 전체 logits로 계산
    out = model(input_ids=input_ids, use_cache=False)
    logits = out.logits[0, prompt_len - 1:-1]
    return torch.nn.functional.cross_entropy(logits.float(), targets)


def train_one(cfg: TrainConfig, run: TrainRun, log: RunLogger) -> dict[str, Any]:
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model

    from .hf_runner import HFRunnerConfig, _load_base
    from .validator import context_from_observation, validate
    from .prompt import extract_state

    out_dir = Path(run.out)
    meta_path = out_dir / "train_meta.json"
    if meta_path.exists():
        try:
            if json.loads(meta_path.read_text(encoding="utf-8")).get("completed"):
                log(f"[{run.name}] 이미 학습 완료 → 건너뜀 ({out_dir})")
                return {"name": run.name, "skipped": True}
        except ValueError:
            pass

    transformers.set_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    t_start = time.time()
    log(f"[{run.name}] 시작: data={run.data} → out={run.out}")

    tokenizer = transformers.AutoTokenizer.from_pretrained(cfg.model_id)
    train_rows = load_jsonl(Path(run.data) / "train.jsonl")
    val_rows = load_jsonl(Path(run.data) / "val.jsonl")

    def encode_all(rows):
        enc, skipped = [], 0
        for r in rows:
            ids, plen = encode_example(tokenizer, r["messages"])
            if len(ids) > cfg.max_seq_len:
                skipped += 1
                continue
            enc.append((ids, plen))
        return enc, skipped

    if cfg.max_val is not None:
        val_rows = val_rows[: cfg.max_val]
    train_enc, skip_tr = encode_all(train_rows)
    val_enc, skip_va = encode_all(val_rows)
    lens = sorted(len(i) for i, _ in train_enc)
    ans = sorted(len(i) - p for i, p in train_enc)
    log(f"[{run.name}] 데이터: train {len(train_enc)} (길이초과 제외 {skip_tr}), val {len(val_enc)} (제외 {skip_va}) | "
        f"토큰 길이 중앙값 {lens[len(lens) // 2]}, 최대 {lens[-1]} | 답변 토큰 중앙값 {ans[len(ans) // 2]}, 최대 {ans[-1]}")

    base, model_class = _load_base(HFRunnerConfig(model_id=cfg.model_id, load_in_4bit=cfg.load_in_4bit,
                                                  compute_dtype=cfg.compute_dtype, device_map={"": 0}))
    big = sorted(((n, p) for n, p in base.named_parameters() if p.device.type == "cuda"),
                 key=lambda x: -x[1].numel() * x[1].element_size())[:6]
    for n, p in big:
        log(f"  큰 텐서: {n} {tuple(p.shape)} {p.dtype} {p.numel() * p.element_size() / 2**30:.2f} GiB")
    moved = offload_to_cpu(base, torch, log)
    log(f"[{run.name}] CPU로 옮긴 용량 {moved:.2f} GiB → VRAM {torch.cuda.memory_allocated() / 2**30:.2f} GiB")
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    if run.init:
        from peft import PeftModel

        if not (Path(run.init) / "adapter_config.json").exists():
            raise FileNotFoundError(f"[{run.name}] 이어서 학습할 Adapter가 없습니다: {run.init}")
        model = PeftModel.from_pretrained(base, run.init, is_trainable=True)
        log(f"[{run.name}] 기존 Adapter에서 이어서 학습: {run.init}")
    else:
        lcfg = LoraConfig(r=cfg.lora.r, lora_alpha=cfg.lora.alpha, lora_dropout=cfg.lora.dropout,
                          target_modules=cfg.lora.target_modules, bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(base, lcfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    log(f"[{run.name}] 모델 로딩 완료 ({model_class}), 학습 파라미터 {trainable:,} / 전체 {total_params:,}, "
        f"VRAM {torch.cuda.memory_allocated() / 2**30:.2f} GiB")

    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(len(train_enc) / cfg.grad_accum)
    total_steps = max(1, math.ceil(steps_per_epoch * cfg.epochs))
    if cfg.max_steps:
        total_steps = min(total_steps, cfg.max_steps)
    warmup = max(1, int(total_steps * cfg.warmup_ratio))
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lambda s: lr_lambda(s, total_steps, warmup))
    log(f"[{run.name}] 설정: epochs {cfg.epochs}, grad_accum {cfg.grad_accum}, 총 {total_steps} step "
        f"(warmup {warmup}), lr {cfg.learning_rate}, LoRA r={cfg.lora.r} alpha={cfg.lora.alpha}")

    use_keep = [True]
    model.train()
    step, micro, tokens_since, oom_count = 0, 0, 0, 0
    losses: list[float] = []
    history: list[dict[str, Any]] = []
    torch.cuda.reset_peak_memory_stats()
    t_log = time.time()
    order: list[int] = []
    done = False
    epoch = 0
    while not done:
        order = list(range(len(train_enc)))
        rng.shuffle(order)
        for idx in order:
            ids, plen = train_enc[idx]
            try:
                with torch.autocast("cuda", dtype=getattr(torch, cfg.compute_dtype)):
                    loss = _loss_on_answer(model, torch, ids, plen, use_keep)
                (loss / cfg.grad_accum).backward()
            except torch.cuda.OutOfMemoryError:
                oom_count += 1
                optim.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                log(f"[{run.name}] 메모리 부족으로 예시 1개 건너뜀 (길이 {len(ids)}, 누적 {oom_count})")
                if oom_count >= 20:
                    raise
                continue
            losses.append(float(loss.detach()))
            tokens_since += len(ids)
            micro += 1
            if micro <= 16:  # 처음 몇 예시는 하나씩 기록해 속도·메모리 문제를 바로 보이게 한다
                free, total = torch.cuda.mem_get_info()
                log(f"[{run.name}]   예시 {micro}: 길이 {len(ids)} · loss {losses[-1]:.3f} · "
                    f"누적 {time.time() - t_log:.1f}초 · 사용 {torch.cuda.memory_allocated() / 2**30:.2f} / "
                    f"최대 {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB · GPU 여유 {free / 2**30:.2f}/{total / 2**30:.2f} GiB"
                    + ("" if use_keep[0] else " · 전체 logits"))
            if micro % cfg.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                optim.step()
                sched.step()
                optim.zero_grad(set_to_none=True)
                step += 1
                if step == 1 or step % 5 == 0 or step == total_steps:
                    elapsed = time.time() - t_start
                    dt = time.time() - t_log
                    avg = sum(losses[-cfg.grad_accum * 5:]) / len(losses[-cfg.grad_accum * 5:])
                    per_step = (time.time() - t_start) / step
                    eta_min = per_step * (total_steps - step) / 60
                    peak = torch.cuda.max_memory_allocated() / 2**30
                    log(f"[{run.name}] step {step}/{total_steps} · loss {avg:.4f} · lr {sched.get_last_lr()[0]:.2e} · "
                        f"{tokens_since / max(dt, 1e-6):.0f} tok/s · VRAM 최대 {peak:.2f} GiB · "
                        f"경과 {elapsed / 60:.1f}분 · 남은 예상 {eta_min:.1f}분"
                        + ("" if use_keep[0] else " · (전체 logits 계산)"))
                    history.append({"step": step, "loss": round(avg, 5), "elapsed_s": round(elapsed, 1)})
                    log.progress({"current": run.name, run.name: {
                        "status": "training", "step": step, "total_steps": total_steps, "loss": round(avg, 5),
                        "eta_min": round(eta_min, 1), "vram_peak_gib": round(peak, 2)}})
                    t_log, tokens_since = time.time(), 0
                if step >= total_steps:
                    done = True
                    break
        epoch += 1

    # ---- 학습이 끝나면 '먼저' 저장한다. 이후 점검이 실패해도 학습 결과는 남는다.
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    meta: dict[str, Any] = {
        "name": run.name,
        "completed": True,
        "base_model": cfg.model_id,
        "data": run.data,
        "init": run.init,
        "config": {k: v for k, v in asdict(cfg).items() if k != "runs"},
        "train_examples": len(train_enc),
        "val_examples": len(val_enc),
        "steps": step,
        "epochs_run": round(step * cfg.grad_accum / max(1, len(train_enc)), 2),
        "final_train_loss": history[-1]["loss"] if history else None,
        "oom_skipped": oom_count,
        "used_logits_to_keep": use_keep[0],
        "vram_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "train_minutes": round((time.time() - t_start) / 60, 1),
        "history": history,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[{run.name}] Adapter 저장 완료 → {out_dir}")

    # ---- 검증 손실
    model.eval()
    try:
        val_losses = []
        with torch.no_grad():
            for ids, plen in val_enc:
                with torch.autocast("cuda", dtype=getattr(torch, cfg.compute_dtype)):
                    val_losses.append(float(_loss_on_answer(model, torch, ids, plen, use_keep)))
        meta["val_loss"] = sum(val_losses) / len(val_losses) if val_losses else None
        log(f"[{run.name}] 검증 손실 {meta['val_loss']:.4f}" if val_losses else f"[{run.name}] 검증 데이터 없음")
    except Exception as exc:
        meta["val_loss_error"] = f"{type(exc).__name__}: {exc}"
        log(f"[{run.name}] 검증 손실 계산 실패(학습 결과는 저장됨): {meta['val_loss_error']}")

    # ---- 생성 점검: 검증 예시 몇 개로 실제 응답 형식 확인
    # 일부 모듈을 CPU로 옮겼기 때문에 model.device는 cpu를 가리킬 수 있다. 입력은 반드시 GPU로 보낸다.
    gen_checks: list[dict[str, Any]] = []
    try:
        log(f"[{run.name}] 생성 점검 시작 (model.device={getattr(model, 'device', '?')})")
        model.config.use_cache = True
        for r in val_rows[: cfg.eval_generate]:
            prompt_text = tokenizer.apply_chat_template(r["messages"][:-1], tokenize=False,
                                                        add_generation_prompt=True, enable_thinking=False)
            enc = tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt").to("cuda:0")
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=256, do_sample=False)
            text = tokenizer.decode(out[0][enc["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
            obs = extract_state(r["messages"][1]["content"])
            v = validate(text, context_from_observation(obs))
            gen_checks.append({"valid": v.valid, "error_type": v.error_type.value if v.error_type else None,
                               "output": text[:300], "reference": r["messages"][-1]["content"][:300]})
        gen_valid = sum(c["valid"] for c in gen_checks)
        meta["generation_check"] = {"valid": gen_valid, "total": len(gen_checks), "samples": gen_checks}
        log(f"[{run.name}] 생성 점검: {gen_valid}/{len(gen_checks)} 규칙 준수")
        for c in gen_checks[:3]:
            log(f"[{run.name}]   예시 출력: {c['output']}")
    except Exception as exc:
        meta["generation_check_error"] = f"{type(exc).__name__}: {exc}"
        log(f"[{run.name}] 생성 점검 실패(학습 결과는 저장됨): {meta['generation_check_error']}")

    duration = time.time() - t_start
    meta["duration_min"] = round(duration / 60, 1)
    meta["finished_at"] = datetime.now().isoformat(timespec="seconds")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    gc_text = meta.get("generation_check")
    log(f"[{run.name}] 완료: {duration / 60:.1f}분")
    log.progress({run.name: {"status": "done", "val_loss": meta.get("val_loss"), "duration_min": meta["duration_min"],
                             "generation_valid": f"{gc_text['valid']}/{gc_text['total']}" if gc_text else None}})

    del model, base, optim
    gc.collect()
    torch.cuda.empty_cache()
    return meta


def train_all(cfg: TrainConfig, only: Sequence[str] | None = None) -> list[dict[str, Any]]:
    results = []
    runs = [r for r in cfg.runs if not only or r.name in only]
    master = RunLogger(Path(cfg.log_dir), "train_all")
    master(f"순차 학습 시작: {[r.name for r in runs]}")
    master.progress({"queue": [r.name for r in runs], "started_at": datetime.now().isoformat(timespec="seconds")})
    for run in runs:
        log = RunLogger(Path(cfg.log_dir), run.name)
        try:
            results.append(train_one(cfg, run, log))
        except Exception as exc:  # 한 Adapter가 실패해도 기록하고 다음으로 넘어간다
            log(f"[{run.name}] 실패: {type(exc).__name__}: {exc}")
            log(traceback.format_exc())
            log.progress({run.name: {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}})
            results.append({"name": run.name, "failed": True, "error": f"{type(exc).__name__}: {exc}"})
            try:
                import torch

                gc.collect()
                torch.cuda.empty_cache()
            except Exception:
                pass
    master(f"순차 학습 종료: {[(r['name'], 'skipped' if r.get('skipped') else 'failed' if r.get('failed') else 'done') for r in results]}")
    master.progress({"current": None, "finished_at": datetime.now().isoformat(timespec="seconds")})
    return results
