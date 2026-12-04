"""여러 시드로 5경기 세트를 연속 실행하고 누적 집계한다.

- 모델은 한 번만 로드하고(호출 쪽에서 Agent를 넘김), 시드마다 세트를 하나씩 돌린다.
- 세트 폴더에 summary.json이 있으면 건너뛴다 → 중간에 멈춰도 다시 실행하면 이어서 진행.
- 시간 상한(max_hours): 지금까지의 세트 평균 시간으로 다음 세트가 상한 안에 끝날지 보고, 아니면 멈춘다.
- 세트가 끝날 때마다 aggregate.json / aggregate.txt를 갱신한다(중간에 확인해도 최신 누적 결과).
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .agents import Agent
from .evaluation import NOTE, load_jsonl, summarize_matches
from .rotation import ADAPTER_SLOTS, run_rotation_set


def set_dirs_under(root: Path) -> list[Path]:
    return sorted(p.parent for p in root.rglob("summary.json"))


def aggregate_dirs(dirs: Iterable[str | Path]) -> dict[str, Any]:
    """세트 폴더들(summary.json + 경기 로그)을 모아 Adapter별 누적 지표를 만든다."""
    dirs = [Path(d) for d in dirs]
    all_events: list[list[dict[str, Any]]] = []
    sets = []
    for d in dirs:
        if not (d / "summary.json").exists():
            continue
        summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        matches = sorted(d.glob("*.jsonl"))
        events = [load_jsonl(m) for m in matches]
        all_events.extend(events)
        sets.append({"set_id": summary.get("set_id") or d.name, "dir": str(d),
                     "match_outcomes": summary.get("match_outcomes")})
    agg = summarize_matches(all_events, set_id="aggregate") if all_events else {"adapters": {}, "matches": [],
                                                                                 "match_outcomes": {}}
    agg.pop("rows", None)
    for a in agg["adapters"].values():
        done = a["wins"] + a["losses"] + a["draws"]
        a["win_rate"] = round(a["wins"] / done, 4) if done else None
    agg.update({
        "set_id": "aggregate",
        "note": NOTE,
        "sets": sets,
        "set_count": len(sets),
        "match_count": len(all_events),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    })
    return agg


def format_aggregate(agg: dict[str, Any]) -> str:
    mo = agg.get("match_outcomes", {})
    lines = [
        f"누적 집계: 세트 {agg.get('set_count', 0)}개, 경기 {agg.get('match_count', 0)}개 (갱신 {agg.get('updated_at')})",
        f"경기 결과: 시민 승 {mo.get('CITIZEN_WIN', 0)} / 마피아 승 {mo.get('MAFIA_WIN', 0)} / "
        f"무승부 {mo.get('DRAW', 0)} / 중단 {mo.get('ABORTED', 0)}",
        "",
        f"{'Adapter':<14}{'승-패-무':>10}{'승률':>8}{'마피아(승-패)':>14}{'시민진영(승-패)':>16}{'무효':>8}{'기권률':>8}{'평균응답':>10}",
    ]
    for name, a in sorted(agg.get("adapters", {}).items()):
        maf = a["by_faction"].get("MAFIA", {})
        cit = a["by_faction"].get("CITIZEN", {})
        wr = "—" if a.get("win_rate") is None else f"{a['win_rate'] * 100:.0f}%"
        inv = "—" if a["invalid_rate"] is None else f"{a['invalid_rate'] * 100:.1f}%"
        ab = "—" if a["abstain_rate"] is None else f"{a['abstain_rate'] * 100:.0f}%"
        lat = "—" if a["avg_latency_ms"] is None else f"{a['avg_latency_ms'] / 1000:.1f}s"
        lines.append(
            f"{name:<14}{a['wins']:>4}-{a['losses']}-{a['draws']:<3}{wr:>8}"
            f"{maf.get('WIN', 0):>9}-{maf.get('LOSS', 0):<4}{cit.get('WIN', 0):>11}-{cit.get('LOSS', 0):<4}"
            f"{inv:>8}{ab:>8}{lat:>10}"
        )
    lines += ["", "※ " + NOTE]
    return "\n".join(lines)


def write_aggregate(agg: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "aggregate.json").write_text(json.dumps(agg, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "aggregate.txt").write_text(format_aggregate(agg) + "\n", encoding="utf-8")


def run_many(
    agents_by_slot: Mapping[str, Agent],
    seeds: Sequence[int],
    *,
    log_root: str | Path,
    prefix: str,
    max_hours: float | None = None,
    include_dirs: Sequence[str | Path] = (),
    metadata: Mapping[str, Any] | None = None,
    clock: Callable[[], float] = time.monotonic,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    if set(agents_by_slot) != set(ADAPTER_SLOTS):
        raise ValueError(f"agents_by_slot must be keyed by {ADAPTER_SLOTS}")
    batch_dir = Path(log_root) / prefix
    batch_dir.mkdir(parents=True, exist_ok=True)
    progress_path = batch_dir / "progress.json"
    start = clock()
    durations: list[float] = []
    done, skipped, stopped_reason = [], [], None

    def refresh() -> dict[str, Any]:
        agg = aggregate_dirs([*map(Path, include_dirs), *set_dirs_under(batch_dir)])
        write_aggregate(agg, batch_dir)
        return agg

    for i, seed in enumerate(seeds):
        set_id = f"{prefix}-seed{seed:03d}"
        set_dir = batch_dir / set_id
        if (set_dir / "summary.json").exists():
            skipped.append(set_id)
            log(f"[{set_id}] 이미 완료 → 건너뜀")
            continue
        elapsed_h = (clock() - start) / 3600
        if max_hours is not None:
            est_h = (sum(durations) / len(durations) / 3600) if durations else 0.0
            if elapsed_h + est_h > max_hours:
                stopped_reason = f"시간 상한 {max_hours}시간 (경과 {elapsed_h:.2f}h, 세트 평균 {est_h * 60:.1f}분)"
                log(f"다음 세트가 시간 안에 끝나지 않을 것으로 보여 멈춤: {stopped_reason}")
                break
        log(f"[{set_id}] 시작 ({i + 1}/{len(seeds)}, 경과 {elapsed_h * 60:.0f}분)")
        t0 = clock()
        res = run_rotation_set(set_id, agents_by_slot, seed=seed, log_dir=set_dir,
                               metadata={**dict(metadata or {}), "batch": prefix})
        durations.append(clock() - t0)
        done.append(set_id)
        mo = res.summary["match_outcomes"]
        log(f"[{set_id}] 완료 {durations[-1] / 60:.1f}분 · 시민 승 {mo['CITIZEN_WIN']} / 마피아 승 {mo['MAFIA_WIN']} / "
            f"무 {mo['DRAW']} / 중단 {mo['ABORTED']}")
        agg = refresh()
        progress_path.write_text(json.dumps({
            "prefix": prefix, "done": done, "skipped": skipped, "remaining_seeds": list(seeds[i + 1:]),
            "elapsed_min": round((clock() - start) / 60, 1),
            "avg_set_min": round(sum(durations) / len(durations) / 60, 1),
            "aggregate_matches": agg["match_count"],
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    agg = refresh()
    agg["run"] = {"done": done, "skipped": skipped, "stopped_reason": stopped_reason,
                  "elapsed_min": round((clock() - start) / 60, 1)}
    write_aggregate(agg, batch_dir)
    log("\n" + format_aggregate(agg))
    return agg
