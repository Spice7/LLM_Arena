"""LLM Arena 명령줄 도구.

    llm-arena run        한 경기 실행 (기본: Mock Agent, --llm-config로 Gemma 4)
    llm-arena rotation   5경기 역할 순환 세트 실행 + summary.json
    llm-arena serve      실시간 관전 서버
    llm-arena poc        Gemma 4 + PEFT 로딩·전환·응답 형식·시간·메모리 측정
    llm-arena make-dummy-adapters   학습하지 않은 LoRA Adapter 5개 생성(전환 검증용)
    llm-arena make-data  성향별 합성 학습 데이터 생성(엔진 기반)
    llm-arena train      성향별 LoRA Adapter 순차 학습(QLoRA)
    llm-arena rotation-many  시드를 바꿔 가며 5경기 세트 연속 실행 + 누적 집계
    llm-arena aggregate  세트 폴더들의 누적 집계

설치 없이 실행할 때: PYTHONPATH=src python -m llm_arena <명령> ...
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from .agents import RandomMockAgent
from .engine import MatchResult, run_match
from .events import EventType, Scope
from .rotation import ADAPTER_SLOTS, run_rotation_set
from .rules import PLAYER_IDS


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _mock_slots(seed: int, invalid_rate: float, delay: float) -> dict[str, RandomMockAgent]:
    return {
        slot: RandomMockAgent(f"mock-{slot}", seed=seed * 100 + i, invalid_rate=invalid_rate, delay=delay)
        for i, slot in enumerate(ADAPTER_SLOTS)
    }


def _llm_slots(config_path: str) -> tuple[dict[str, Any], dict[str, Any]]:
    from .llm_setup import agents_by_slot, load_runner

    print(f"모델 로딩 중… ({config_path})")
    runner = load_runner(config_path)
    print(f"로딩 완료: {getattr(runner, 'load_seconds', 0):.1f}초")
    return agents_by_slot(runner, runner.cfg.adapters), runner.describe()


def _print_public(result: MatchResult) -> None:
    for e in result.events:
        if e.visibility.scope is not Scope.PUBLIC:
            continue
        d = e.data
        if e.type is EventType.PHASE_START:
            print(f"\n=== Day {e.day} {d['phase']} ===")
        elif e.type is EventType.SPEECH:
            print(f"  {d['player_id']}: {d['message']}")
        elif e.type is EventType.PLAYER_PASSED:
            print(f"  {d['player_id']}: (PASS)")
        elif e.type is EventType.PLAYER_ENDED_DISCUSSION:
            print(f"  {d['player_id']}: (END)")
        elif e.type is EventType.VOTE_RESULT:
            ballots = ", ".join(f"{v}→{b['target'] or '기권'}" for v, b in d["ballots"].items())
            print(f"  [투표 {d['round']}차] {ballots} | 득표 {d['counts']}")
        elif e.type is EventType.PLAYER_ELIMINATED:
            print(f"  ▶ {d['player_id']} 탈락")
        elif e.type is EventType.NO_ELIMINATION:
            print(f"  ▶ 탈락자 없음 ({d['reason']})")
        elif e.type is EventType.NIGHT_RESULT:
            print(f"  ▶ 밤 결과: {', '.join(d['deaths']) + ' 사망' if d['deaths'] else '사망자 없음'}")


# ---------------------------------------------------------------- commands
def cmd_run(args: argparse.Namespace) -> int:
    match_id = args.match_id or f"m-{_stamp()}"
    log = args.log or str(Path(args.log_dir) / f"{match_id}.jsonl")
    if args.llm_config:
        slots, runner_info = _llm_slots(args.llm_config)
        metadata = {"runner": runner_info}
    else:
        base = args.agent_seed if args.agent_seed is not None else (args.seed if args.seed is not None else 0)
        slots = _mock_slots(base, args.invalid_rate, args.delay)
        metadata = {"runner": "RandomMockAgent", "invalid_rate": args.invalid_rate}
    agents = {pid: slots[slot] for pid, slot in zip(PLAYER_IDS, ADAPTER_SLOTS)}
    metadata["adapter_slots"] = dict(zip(PLAYER_IDS, ADAPTER_SLOTS))
    print(f"경기 시작: {match_id}  (실시간 로그: {log})")
    result = run_match(match_id, agents, seed=args.seed, metadata=metadata, log_path=log)
    if not args.quiet:
        _print_public(result)
    print("\n" + json.dumps(result.summary(), ensure_ascii=False, indent=2))
    return 0 if result.error is None else 2


def cmd_rotation(args: argparse.Namespace) -> int:
    set_id = args.set_id or f"s-{_stamp()}"
    log_dir = Path(args.log_dir) / set_id
    if args.llm_config:
        slots, runner_info = _llm_slots(args.llm_config)
        metadata: dict[str, Any] = {"runner": runner_info}
    else:
        seed = args.agent_seed if args.agent_seed is not None else (args.seed or 0)
        slots = _mock_slots(seed, args.invalid_rate, args.delay)
        metadata = {"runner": "RandomMockAgent", "invalid_rate": args.invalid_rate}
    print(f"5경기 세트 시작: {set_id}  (로그 폴더: {log_dir})")
    res = run_rotation_set(set_id, slots, seed=args.seed, log_dir=log_dir, metadata=metadata)
    for m in res.matches:
        print(f"  {m.match_id}: {m.status.value} {m.winner.value if m.winner else '-'} (day {m.final_day})")
    print("\nAdapter별 결과 (승-패-무 / 중단):")
    for slot, a in res.summary["adapters"].items():
        rate = "—" if a["invalid_rate"] is None else f"{a['invalid_rate'] * 100:.1f}%"
        print(f"  {slot}: {a['wins']}-{a['losses']}-{a['draws']} / {a['aborted']}  무효 출력 {rate}")
    print(f"\n요약: {log_dir / 'summary.json'}")
    print("※ " + res.summary["note"])
    return 0


def cmd_rotation_many(args: argparse.Namespace) -> int:
    from .batch import run_many

    if args.llm_config:
        slots, runner_info = _llm_slots(args.llm_config)
        metadata: dict[str, Any] = {"runner": runner_info}
        inactive = [s for s, c in (runner_info.get("adapter_check") or {}).items() if not c.get("active")]
        if inactive:
            raise SystemExit(f"학습 가중치가 비어 있는 Adapter가 있어 중단합니다: {inactive}")
    else:
        slots = _mock_slots(args.start_seed, args.invalid_rate, args.delay)
        metadata = {"runner": "RandomMockAgent"}
    seeds = list(range(args.start_seed, args.start_seed + args.count))
    print(f"연속 세트 시작: {args.prefix} · 시드 {seeds[0]}~{seeds[-1]} · 시간 상한 {args.max_hours}시간")
    run_many(slots, seeds, log_root=args.log_dir, prefix=args.prefix, max_hours=args.max_hours,
             include_dirs=args.include or (), metadata=metadata)
    return 0


def cmd_aggregate(args: argparse.Namespace) -> int:
    from .batch import aggregate_dirs, format_aggregate, set_dirs_under, write_aggregate

    dirs: list[Path] = []
    for d in args.dirs:
        p = Path(d)
        dirs.extend([p] if (p / "summary.json").exists() else set_dirs_under(p))
    agg = aggregate_dirs(dirs)
    if args.out:
        write_aggregate(agg, Path(args.out))
    print(format_aggregate(agg))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from .spectator.server import serve

    serve(args.log_dir, args.host, args.port)
    return 0


def cmd_poc(args: argparse.Namespace) -> int:
    from .llm_setup import load_runner
    from .poc import run_poc, write_report

    print(f"모델 로딩 중… ({args.llm_config})")
    runner = load_runner(args.llm_config)
    print(f"로딩 완료: {runner.load_seconds:.1f}초, 메모리: {runner.memory_report()}")
    report = run_poc(runner, include_base=not args.no_base, repeats=args.repeats)
    path = write_report(report, args.report or f"logs/poc-{_stamp()}.json")
    print("\n" + json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"보고서: {path}")
    return 0


def cmd_make_dummy(args: argparse.Namespace) -> int:
    from .hf_runner import make_dummy_adapters
    from .llm_setup import ML_INSTALL_HINT

    names = [n.strip() for n in args.names.split(",") if n.strip()]
    try:
        paths = make_dummy_adapters(args.out, names, model_id=args.model_id, load_in_4bit=not args.no_4bit)
    except ModuleNotFoundError as exc:
        raise SystemExit(f"{ML_INSTALL_HINT}\n(없는 모듈: {exc.name})") from None
    print("생성한 Adapter (학습 안 됨, 출력은 Base Model과 같음):")
    for p in paths:
        print(f"  {p}")
    return 0


def cmd_make_data(args: argparse.Namespace) -> int:
    import time

    from .synth.dataset import add_real_speeches, build, write

    t0 = time.perf_counter()
    print(f"합성 데이터 생성 중… (성향당 {args.per_style}개, 검증 {args.val_ratio:.0%}, seed {args.seed})")
    result = build(per_style=args.per_style, val_ratio=args.val_ratio, seed=args.seed)
    if args.real_logs:
        from .replay import collect_real_speeches

        turns, stats = collect_real_speeches(args.real_logs, slots=args.real_slots.split(","))
        result.real_stats = stats
        added = add_real_speeches(result, turns, per_style=args.real_per_style, seed=args.seed)
        print(f"실제 경기 발언 추가: {added}")
    manifest = write(result, args.out, per_style=args.per_style, val_ratio=args.val_ratio, seed=args.seed)
    print(f"완료: 시뮬레이션 {manifest['games_simulated']}경기, {time.perf_counter() - t0:.1f}초")
    for style, st in manifest["styles"].items():
        tr, va = st["train"], st["val"]
        print(f"  {style:<10} {st['name_ko']:<7} train {tr['examples']:>4} / val {va['examples']:>3}  "
              f"구성 {tr['by_category']}  고유 발언 {tr['unique_messages']}")
    print(f"출력: {Path(args.out).resolve()}  (manifest.json, preview.txt 참고)")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from .llm_setup import ML_INSTALL_HINT
    from .train import TrainConfig, train_all

    cfg = TrainConfig.from_json(args.config)
    if args.smoke:
        # 본 학습 전 빠른 점검: 첫 Adapter만 1 step 학습 → 저장 → 검증 손실 → 생성 점검까지 전 과정을 한 번 돈다.
        import shutil
        from dataclasses import replace

        first = cfg.runs[0]
        smoke_out = Path("adapters/_smoke") / first.name
        shutil.rmtree(smoke_out, ignore_errors=True)
        cfg.runs = [replace(first, out=str(smoke_out))]
        cfg.max_steps, cfg.max_val, cfg.eval_generate = 1, 4, 2
        cfg.log_dir = str(Path(cfg.log_dir) / "smoke")
        results = train_all(cfg)
        meta_path = smoke_out / "train_meta.json"
        ok = (not results[0].get("failed") and meta_path.exists())
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if ok else {}
        ok = ok and "val_loss" in meta  # 필수: 학습 → 저장 → 검증 손실
        if ok and "generation_check" not in meta:
            # 생성 점검은 학습 결과 저장과 무관하므로 경고만 하고 본 학습은 진행한다.
            print("SMOKE TEST WARNING: generation check failed:", meta.get("generation_check_error"))
        print("SMOKE TEST:", "OK" if ok else "FAILED")
        return 0 if ok else 1
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    if args.epochs is not None:
        cfg.epochs = args.epochs
    only = [n.strip() for n in args.only.split(",")] if args.only else None
    try:
        results = train_all(cfg, only=only)
    except ModuleNotFoundError as exc:
        raise SystemExit(f"{ML_INSTALL_HINT}\n(없는 모듈: {exc.name})") from None
    failed = [r["name"] for r in results if r.get("failed")]
    return 1 if failed else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llm-arena", description="LLM Arena — 마피아형 멀티 에이전트 게임")
    sub = parser.add_subparsers(dest="command", required=True)

    def agent_opts(p: argparse.ArgumentParser) -> None:
        p.add_argument("--seed", type=int, default=None, help="엔진 시드(역할 배정·발언자 선정)")
        p.add_argument("--agent-seed", type=int, default=None, help="Mock Agent 시드(기본: --seed)")
        p.add_argument("--invalid-rate", type=float, default=0.0, help="Mock이 잘못된 출력을 낼 확률")
        p.add_argument("--delay", type=float, default=0.0, help="Mock 응답 지연(초) — 관전 화면 시연용")
        p.add_argument("--llm-config", default=None, help="LLM 설정 JSON (지정하면 Mock 대신 Gemma 4 사용)")
        p.add_argument("--log-dir", default="logs", help="로그 폴더 (기본: logs)")

    p_run = sub.add_parser("run", help="한 경기 실행")
    agent_opts(p_run)
    p_run.add_argument("--match-id", default=None)
    p_run.add_argument("--log", default=None, help="로그 파일 경로 (기본: <log-dir>/<match-id>.jsonl)")
    p_run.add_argument("--quiet", action="store_true", help="공개 진행 내용 출력 생략")
    p_run.set_defaults(func=cmd_run)

    p_rot = sub.add_parser("rotation", help="5경기 역할 순환 세트 실행")
    agent_opts(p_rot)
    p_rot.add_argument("--set-id", default=None)
    p_rot.set_defaults(func=cmd_rotation)

    p_many = sub.add_parser("rotation-many", help="시드를 바꿔 가며 5경기 세트 연속 실행")
    agent_opts(p_many)
    p_many.add_argument("--prefix", default="batch1", help="묶음 이름(같은 이름으로 다시 실행하면 이어서 진행)")
    p_many.add_argument("--start-seed", type=int, default=2)
    p_many.add_argument("--count", type=int, default=16, help="최대 세트 수")
    p_many.add_argument("--max-hours", type=float, default=None, help="이 시간을 넘길 것 같으면 새 세트를 시작하지 않음")
    p_many.add_argument("--include", nargs="*", default=None, help="누적 집계에 함께 넣을 기존 세트 폴더")
    p_many.set_defaults(func=cmd_rotation_many)

    p_agg = sub.add_parser("aggregate", help="세트 폴더들의 누적 집계")
    p_agg.add_argument("dirs", nargs="+", help="세트 폴더 또는 그 상위 폴더")
    p_agg.add_argument("--out", default=None, help="aggregate.json/txt 저장 폴더")
    p_agg.set_defaults(func=cmd_aggregate)

    p_srv = sub.add_parser("serve", help="실시간 관전 서버")
    p_srv.add_argument("--log-dir", default="logs")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.set_defaults(func=cmd_serve)

    p_poc = sub.add_parser("poc", help="Gemma 4 + PEFT 최소 검증")
    p_poc.add_argument("--llm-config", required=True)
    p_poc.add_argument("--report", default=None)
    p_poc.add_argument("--repeats", type=int, default=1)
    p_poc.add_argument("--no-base", action="store_true", help="Adapter 없는 Base Model 측정 생략")
    p_poc.set_defaults(func=cmd_poc)

    p_dummy = sub.add_parser("make-dummy-adapters", help="학습하지 않은 LoRA Adapter 생성")
    p_dummy.add_argument("--out", default="adapters/dummy")
    p_dummy.add_argument("--names", default=",".join(ADAPTER_SLOTS))
    p_dummy.add_argument("--model-id", default="google/gemma-4-E4B-it")
    p_dummy.add_argument("--no-4bit", action="store_true")
    p_dummy.set_defaults(func=cmd_make_dummy)

    p_data = sub.add_parser("make-data", help="성향별 합성 학습 데이터 생성")
    p_data.add_argument("--out", default="data/synth")
    p_data.add_argument("--per-style", type=int, default=600, help="성향당 예시 수(학습+검증)")
    p_data.add_argument("--val-ratio", type=float, default=0.1)
    p_data.add_argument("--seed", type=int, default=0)
    p_data.add_argument("--real-logs", nargs="*", default=None, help="실제 경기 로그 폴더(재생 후 필터 통과 발언을 섞음)")
    p_data.add_argument("--real-per-style", type=int, default=30, help="성향당 섞을 실제 발언 수")
    p_data.add_argument("--real-slots", default="E", help="발언을 가져올 슬롯(쉼표 구분)")
    p_data.set_defaults(func=cmd_make_data)

    p_train = sub.add_parser("train", help="성향별 LoRA Adapter 순차 학습")
    p_train.add_argument("--config", default="configs/train.json")
    p_train.add_argument("--only", default=None, help="일부만 학습(쉼표 구분, 예: logical,social)")
    p_train.add_argument("--max-steps", type=int, default=None, help="시험용: optimizer step 상한")
    p_train.add_argument("--epochs", type=float, default=None)
    p_train.add_argument("--smoke", action="store_true", help="본 학습 전 전체 과정 빠른 점검(1 step)")
    p_train.set_defaults(func=cmd_train)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
