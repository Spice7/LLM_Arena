"""성향별 발언 템플릿과 사실 기반 '근거 문장'.

규칙
- 플레이어는 항상 "P3님"처럼 '님'을 붙인다. 그래서 조사는 늘 을/이/은/과/에게로 고정된다.
- 근거 문장(reason)은 Observation에 실제로 있는 사실만 말한다(투표 기록, 발언 횟수, 사망, 경찰 주장).
  마피아의 거짓말은 자기 역할·의도에 대한 것이고, 공개 기록을 지어내지 않는다.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .facts import Facts, vote_counts

N = lambda pid: f"{pid}님"  # noqa: E731

# ------------------------------------------------------------------ templates
OPEN_DAY1 = {
    "logical": [
        "아직 판단할 근거가 없습니다. 오늘은 각자 발언과 투표 기록을 남겨 두고, 그걸 바탕으로 추리합시다.",
        "첫날이라 정보가 부족합니다. 발언의 일관성을 기준으로 보겠습니다. {t}의 생각부터 듣고 싶습니다.",
        "지금 확실한 건 마피아가 한 명이라는 것뿐입니다. 무리한 지목보다 근거 있는 의견을 모읍시다.",
        "근거 없이 투표하면 시민이 손해입니다. 오늘 나온 발언을 기억해 두고 투표 직전에 비교하겠습니다.",
        "첫날은 발언 내용보다 태도를 보겠습니다. 지목할 때 이유를 함께 말하는지가 중요합니다.",
        "추리할 재료를 모으는 게 우선입니다. {t}부터 차례로 의견을 들어 봤으면 합니다.",
        "오늘 투표 결과가 내일 추리의 핵심 자료가 됩니다. 누구에게 왜 투표하는지 다들 밝혀 주세요.",
    ],
    "aggressive": [
        "시간 끌 필요 없습니다. 말 아끼는 사람부터 보겠습니다. {t}, 먼저 입장 밝혀 주세요.",
        "마피아는 한 명뿐입니다. 오늘 바로 찾아냅시다. 저는 적극적으로 의견 내겠습니다.",
        "첫날이라도 그냥 넘기면 안 됩니다. {t}부터 이야기 들어 보죠.",
        "저는 시민입니다. 숨는 사람은 오늘 투표 대상이 될 겁니다.",
        "다들 눈치만 보지 말고 의심 가는 사람 바로 말합시다. 저부터 {t}을 지켜보겠습니다.",
        "조용히 넘어가면 마피아만 좋습니다. 오늘 안에 한 명은 정해야 합니다.",
        "기권은 마피아를 돕는 겁니다. 오늘은 모두 투표합시다.",
    ],
    "cautious": [
        "아직 아무것도 모르는 상태라 섣불리 지목하지 않겠습니다. 다른 분들 의견을 먼저 듣고 싶습니다.",
        "첫날은 정보가 너무 적네요. 조금 지켜보다가 의견을 내겠습니다.",
        "혹시 다들 생각하는 기준이 있으신가요? 저는 발언 흐름을 보면서 판단하려고 합니다.",
        "괜히 잘못 찍으면 시민만 줄어듭니다. 신중하게 갔으면 합니다.",
        "아직은 듣는 쪽에 있겠습니다. 의심이 가는 부분이 생기면 그때 말씀드릴게요.",
        "첫날부터 누군가를 몰아가는 건 조심스럽네요. 근거가 나올 때까지 기다려 보겠습니다.",
        "{t}의 생각을 먼저 들어 보고 싶습니다. 저는 아직 판단이 서지 않았어요.",
    ],
    "social": [
        "안녕하세요 여러분, 저는 시민입니다. 우리 같이 차근차근 이야기해 봐요.",
        "다들 반갑습니다. 서로 의견을 많이 나눠야 마피아를 찾을 수 있을 것 같아요. {t} 생각은 어떠세요?",
        "첫날이니까 너무 몰아가지 말고, 다 같이 의견을 모아 봤으면 좋겠어요.",
        "여러분 각자 느낀 점을 편하게 말해 주세요. 저도 솔직하게 말할게요.",
        "우리 시민끼리 믿고 이야기해 봐요. {t}도 한마디 해 주실래요?",
        "다들 긴장하신 것 같아요. 천천히 한 명씩 의견을 나눠 봐요.",
        "마피아는 한 명뿐이니까 우리가 힘을 모으면 찾을 수 있어요. 다들 생각을 들려주세요.",
    ],
}

NIGHT_DEATH = {
    "logical": [
        "어젯밤 {x}이 사망했습니다. 마피아가 누구를 위협으로 봤는지 생각해 볼 필요가 있습니다.",
        "{x}이 밤에 사망했습니다. {x}이 누구를 의심했는지 다시 봐야 합니다.",
        "{x}이 사망했습니다. 마피아에게 {x}이 방해가 됐다는 뜻이니, 그 이유를 따져 봅시다.",
    ],
    "aggressive": [
        "{x}이 당했습니다. 이제 더는 미룰 수 없습니다.",
        "어젯밤 {x}이 죽었습니다. 오늘은 반드시 마피아를 잡아야 합니다.",
        "{x}까지 잃었습니다. 오늘 못 잡으면 끝입니다.",
    ],
    "cautious": [
        "{x}이 사망했네요. 마음이 무겁지만 차분하게 다시 생각해 보겠습니다.",
        "어젯밤 {x}이 희생됐습니다. 성급하게 결론 내지 않도록 조심해야겠습니다.",
        "{x}이 떠났네요. 남은 사람이 적으니 이번 투표는 더 신중해야 할 것 같습니다.",
    ],
    "social": [
        "{x}이 떠났네요. 남은 우리끼리 힘을 모아야 해요.",
        "어젯밤 {x}을 잃었습니다. 여러분, 이럴 때일수록 같이 정리해 봐요.",
        "{x}이 없어서 너무 아쉬워요. {x}의 몫까지 우리가 마피아를 찾아요.",
    ],
}

NIGHT_NONE = {
    "logical": ["어젯밤에는 사망자가 없었습니다. 공격이 막혔거나 마피아가 행동하지 않았다는 뜻입니다.",
                "사망자가 없었습니다. 의사가 막았을 가능성도 있으니 그 점도 고려하겠습니다."],
    "aggressive": ["사망자가 없었다고 안심할 때가 아닙니다. 오늘 바로 찾아냅시다.",
                   "아무도 안 죽었습니다. 기회가 왔을 때 잡아야 합니다."],
    "cautious": ["다행히 어젯밤에는 아무도 죽지 않았네요. 그래도 방심하지 않겠습니다.",
                 "사망자가 없어서 다행이에요. 이번에는 정보가 적으니 더 조심하겠습니다."],
    "social": ["어젯밤엔 모두 무사했어요! 이 분위기 이어서 같이 마피아를 찾아봐요.",
               "다들 무사해서 다행이에요. 오늘도 같이 힘을 모아 봐요."],
}

ACCUSE = {
    "logical": [
        "{reason} 이 점을 근거로 저는 {t}을 가장 의심합니다.",
        "근거를 말씀드리겠습니다. {reason} 현재로서는 {t}이 마피아일 가능성이 가장 높다고 봅니다.",
        "정리하면, {reason} 그래서 저는 {t}을 의심하고 있습니다.",
        "{reason} 우연일 수도 있지만 지금 기록으로는 {t}이 제일 수상합니다.",
    ],
    "aggressive": [
        "{reason} {t}, 마피아 확실합니다.",
        "더 볼 것도 없습니다. {reason} 오늘은 {t} 갑시다.",
        "{reason} 저는 {t}을 찍겠습니다. 다들 따라오세요.",
        "{t} 수상합니다. {reason} 변명해 보세요.",
    ],
    "cautious": [
        "아직 단정하기는 이르지만, {reason} 그래서 {t}이 조금 의심스럽습니다.",
        "확신은 없습니다. 다만 {reason} {t}의 해명을 듣고 싶네요.",
        "{reason} 제가 잘못 본 걸 수도 있지만 지금은 {t} 쪽이 이상해 보입니다.",
    ],
    "social": [
        "여러분, {reason} 저는 {t}이 좀 의심스러워요. 다들 어떻게 생각하세요?",
        "{reason} 그래서 저는 {t} 쪽이 의심스러워요. 같이 판단해 봐요.",
        "솔직히 말하면 {reason} {t}, 해명해 주시면 좋겠어요.",
    ],
}

QUESTION_WRAP = {
    "logical": ["{q} 그 판단 근거가 궁금합니다.", "{q} 설명을 들어 보고 판단하겠습니다."],
    "aggressive": ["{q} 바로 대답하세요.", "{q} 얼버무리면 의심하겠습니다."],
    "cautious": ["{q} 혹시 이유가 있으셨는지 궁금해서요.", "{q} 제가 놓친 게 있다면 알려 주세요."],
    "social": ["{q} 편하게 말씀해 주세요.", "{q} 다 같이 들어 보면 좋겠어요."],
}

AGREE = {
    "logical": ["{a}의 지적에 동의합니다. {t}을 의심할 근거가 쌓이고 있습니다.",
                "{a}의 분석이 타당해 보입니다. 저도 {t}이 수상하다고 봅니다."],
    "aggressive": ["{a} 말이 맞습니다. {t} 잡읍시다.", "{a} 말 그대로입니다. {t}, 마피아 맞습니다."],
    "cautious": ["{a}의 의견도 일리가 있네요. {t}을 조금 더 의심하며 지켜보겠습니다.",
                 "{a}의 말을 듣고 보니 저도 {t}이 조금 이상해 보입니다."],
    "social": ["저도 {a}과 같은 생각이에요. {t}이 의심스러워요, 같이 살펴봐요.",
               "{a} 말씀에 공감해요. {t}이 수상하다는 데 저도 한 표예요."],
}

DEFEND = {
    "logical": ["{a}이 저를 의심하시는데, 저를 지목할 근거는 아직 나오지 않았습니다.",
                "{a}이 저를 지목하셨지만, 기록상 저를 의심할 만한 행동은 없었습니다.",
                "{a}이 저를 의심하시는 이유를 구체적으로 말씀해 주시면 하나씩 답하겠습니다."],
    "aggressive": ["{a}, 저를 몰아가는 이유가 뭡니까? 오히려 그렇게 서두르는 쪽이 수상합니다.",
                   "{a}, 저를 찍을 시간에 진짜 마피아를 찾으세요.",
                   "{a}, 근거도 없이 저를 몰아가는 건 마피아나 하는 짓입니다."],
    "cautious": ["{a}이 저를 의심하시는 건 이해하지만, 저는 정말 시민입니다. 조금만 더 지켜봐 주세요.",
                 "{a}이 저를 의심하시니 당황스럽네요. 저는 시민이라 할 말이 많지는 않습니다."],
    "social": ["{a}, 오해예요. 저는 시민이에요. 우리끼리 싸우면 마피아만 좋아해요.",
               "{a}, 저를 의심하셔서 서운해요. 저는 정말 시민이고 같이 마피아를 찾고 싶어요."],
}

CLAIM_CITIZEN = {
    "logical": ["분명히 말씀드리면 저는 시민입니다.", "참고로 저는 시민입니다."],
    "aggressive": ["저는 시민입니다. 확실히요.", "저는 시민입니다. 의심할 거면 다른 데 하세요."],
    "cautious": ["저는 시민입니다.", "저는 시민이에요. 믿어 주셨으면 해요."],
    "social": ["저는 시민이에요, 믿어 주세요.", "저는 시민이니까 같이 마피아를 찾아요."],
}

PLAN_VOTE = {
    "logical": ["지금까지 기록으로 보면 후보는 {t}과 {u}으로 좁혀집니다.",
                "현재 의심이 모이는 건 {t}과 {u}입니다. 둘 중 근거가 더 많은 쪽에 투표하겠습니다."],
    "aggressive": ["오늘 투표는 {t} 아니면 {u}입니다. 표 흩어지지 않게 합시다.",
                   "{t}과 {u} 말고는 볼 필요 없습니다. 둘 중 하나로 갑시다."],
    "cautious": ["아직 모르겠지만 {t}과 {u} 중에 고민하고 있습니다.",
                 "굳이 고르자면 {t}과 {u} 중 한 명이라고 생각하지만 확신은 없습니다."],
    "social": ["다들 {t}과 {u} 이야기를 많이 하시네요. 이 둘 중에서 같이 정해 봐요.",
               "{t}과 {u} 중에서 다 같이 한 사람으로 모아 봐요. 표가 갈리면 안 돼요."],
}

REACT_CLAIM = {
    "logical": ["{c}의 조사 결과를 믿습니다. {t}이 마피아가 맞는지 반박을 들어 보고, 없다면 {t}에게 투표하겠습니다."],
    "aggressive": ["{c}이 경찰이라고 했습니다. {t} 바로 잡읍시다."],
    "cautious": ["{c}의 말을 믿어 보고 싶네요. 그래도 {t}의 해명은 들어 보고 싶습니다."],
    "social": ["{c}이 용기 내서 말해 줬어요. 저는 {c}을 믿어요. {t} 쪽으로 가요."],
}

# 마피아 전용: 경찰 주장으로 자신이 지목됐을 때
COUNTER_CLAIM = {
    "logical": ["{c}이 경찰이라는 증거는 없습니다. 저를 지목한 건 마피아의 거짓 주장일 수 있습니다."],
    "aggressive": ["{c}, 거짓말하지 마세요. 가짜 경찰이 저를 몰아가고 있습니다."],
    "cautious": ["저는 마피아가 아닙니다. {c}의 말만 믿고 투표하기엔 너무 위험하지 않을까요?"],
    "social": ["여러분, {c}의 말이 진짜인지 아무도 확인할 수 없어요. 저는 시민이에요."],
}

# 시민 전용: 경찰을 자칭한 사람이 나를 마피아로 지목했을 때(시민인 나는 그 주장이 거짓임을 안다)
FALSE_CLAIM_ON_ME = {
    "logical": ["{c}이 저를 마피아라고 했지만 저는 시민입니다. 그렇다면 거짓 경찰인 {c}이 마피아입니다."],
    "aggressive": ["{c}, 거짓말입니다. 저는 시민이니까 {c}이 마피아 확실합니다."],
    "cautious": ["저는 정말 시민입니다. 그래서 저를 지목한 {c}의 주장이 이상하다고 생각합니다."],
    "social": ["여러분, 저는 시민이에요. {c}이 왜 거짓말을 하는지 의심스러워요."],
}

# 근거가 될 기록이 아직 없을 때(주로 1일차): 사실을 지어내지 않고 인상·제안만 말한다
SOFT = {
    "logical": [
        "아직 기록이 적어서 판단은 보류하겠습니다. 다만 {t}의 다음 발언을 주의 깊게 보겠습니다.",
        "지금은 근거가 부족합니다. 투표 전에 {t}을 포함해 모두의 의견을 한 번씩 들어 봅시다.",
    ],
    "aggressive": [
        "다들 너무 조용합니다. {t}부터 누구를 의심하는지 말해 보세요.",
        "이대로면 아무것도 못 찾습니다. 저는 {t}을 지켜보겠습니다.",
    ],
    "cautious": [
        "아직은 누구를 의심해야 할지 모르겠습니다. 조금 더 이야기를 들어 보고 싶어요.",
        "섣불리 말하기 어렵네요. {t}의 생각도 궁금합니다.",
    ],
    "social": [
        "아직 다들 탐색 중인 것 같아요. {t}도 편하게 의견 말해 주세요!",
        "누구 한 명 몰아가기보다는 다 같이 이야기를 더 나눠 봐요.",
    ],
}

# 근거가 될 기록이 아직 없을 때의 추가 문장(위 SOFT에 합쳐진다)
SOFT_MORE = {
    "logical": [
        "판단 근거가 될 기록이 아직 없습니다. 투표에서 누가 누구를 고르는지부터 보겠습니다.",
        "의심할 만한 사실이 아직 없습니다. {t}이 어떤 기준으로 판단하는지 듣고 싶습니다.",
    ],
    "aggressive": [
        "말 돌리지 말고 다들 의심 가는 사람 하나씩 대세요. {t}부터요.",
        "아무 말 안 하는 사람이 제일 수상해질 겁니다. 저는 계속 지켜봅니다.",
    ],
    "cautious": [
        "솔직히 아직은 다 비슷해 보여요. 조금만 더 지켜보고 싶습니다.",
        "지금 지목하면 틀릴 가능성이 커 보여요. 이야기를 더 들어 볼게요.",
    ],
    "social": [
        "아직 아무도 확실하지 않으니 서로 너무 몰아가지 말아요. {t} 생각도 듣고 싶어요.",
        "다들 의견을 조금씩만 더 내 주시면 좋겠어요. 같이 정리해 볼게요.",
    ],
}
for _k, _v in SOFT_MORE.items():
    SOFT[_k].extend(_v)

POLICE_CLAIM = [
    "제가 경찰입니다. {n}일차 밤에 {t}을 조사했는데 {result}",
]

CLOSERS = {
    "logical": ["", "", "다른 분들 근거도 듣고 싶습니다.", "반론 있으면 말씀해 주세요."],
    "aggressive": ["", "", "시간 없습니다.", "망설이면 집니다."],
    "cautious": ["", "", "제 생각이 틀렸다면 말씀해 주세요.", "조금 더 지켜보겠습니다."],
    "social": ["", "", "다들 의견 들려주세요!", "같이 힘내요."],
}


# ------------------------------------------------------------------ reasons
@dataclass(frozen=True)
class Reason:
    kind: str
    text: str
    weight: float


def _vote_label(round_: int) -> str:
    return "투표" if round_ == 1 else "재투표"


def reasons_for(facts: Facts, target: str) -> list[Reason]:
    """target을 의심할 '사실 기반' 근거 후보. 기록에 없는 일은 말하지 않는다."""
    me, t = facts.me, N(target)
    out: list[Reason] = []

    for c in facts.claims:
        if c.target == target and c.is_mafia and c.claimer != me and c.claimer in facts.alive:
            out.append(Reason("claim", f"{N(c.claimer)}이 경찰이라며 {t}을 마피아로 지목했습니다.", 5.0))

    if any(m.speaker == target and m.target == me and m.suspect for m in facts.mentions):
        out.append(Reason("accused_me", f"{t}이 저를 의심하며 몰아가고 있습니다.", 2.0))

    for dead, night in facts.killed_at_night.items():
        if any(m.speaker == dead and m.target == target and m.suspect for m in facts.mentions):
            out.append(Reason("died_accuser", f"{N(dead)}이 {t}을 의심하다가 {night}일차 밤에 사망했습니다.", 3.0))

    for dead, night in facts.killed_at_night.items():
        for bal in facts.ballots:
            if bal.voter == dead and bal.target == target and bal.day == night:
                out.append(Reason("died_voter", f"{N(dead)}은 {bal.day}일차 {_vote_label(bal.round)}에서 {t}에게 "
                                                f"표를 줬는데 그날 밤 사망했습니다.", 2.5))
                break

    my_votes = [b for b in facts.ballots if b.voter == target]
    if my_votes:
        b = my_votes[-1]
        label = _vote_label(b.round)
        if b.target is None:
            out.append(Reason("abstained", f"{t}은 {b.day}일차 {label}에서 기권했습니다.", 1.0))
        elif b.target == me:
            out.append(Reason("voted_me", f"{t}은 {b.day}일차 {label}에서 저에게 표를 줬습니다.", 1.5))
        else:
            out.append(Reason("voted", f"{t}은 {b.day}일차 {label}에서 {N(b.target)}에게 표를 줬습니다.", 1.0))

    last = facts.last_vote_round()
    if last:
        n = vote_counts(facts, *last).get(target, 0)
        if n >= 2:
            out.append(Reason("got_votes", f"{t}은 {last[0]}일차 {_vote_label(last[1])}에서 {n}표를 받았습니다.", 1.2))

    if facts.phase == "DISCUSSION":
        today = facts.speeches_today()
        if not facts.speeches_today(target) and len(today) >= 3:
            out.append(Reason("quiet", f"{t}은 오늘 아직 한 번도 발언하지 않았습니다.", 1.0))

    acc = [m for m in facts.accusations_against(target) if m.speaker != me]
    speakers = {m.speaker for m in acc}
    if len(speakers) >= 2:
        out.append(Reason("accused_many", f"{t}을 의심하는 의견이 여러 사람에게서 나왔습니다.", 1.5))
    return out


def pick_reason(facts: Facts, target: str, rng: random.Random) -> Reason | None:
    cands = reasons_for(facts, target)
    if not cands:
        return None
    return rng.choices(cands, weights=[c.weight for c in cands])[0]


def question_for(facts: Facts, target: str, rng: random.Random) -> str | None:
    t = N(target)
    qs: list[str] = []
    votes = [b for b in facts.ballots if b.voter == target]
    if votes:
        b = votes[-1]
        if b.target is None:
            qs.append(f"{t}, {b.day}일차 {_vote_label(b.round)}에서 왜 기권하셨나요?")
        elif b.target == facts.me:
            qs.append(f"{t}, {b.day}일차 {_vote_label(b.round)}에서 왜 저에게 투표하셨나요?")
        else:
            qs.append(f"{t}, {b.day}일차 {_vote_label(b.round)}에서 왜 {N(b.target)}에게 투표하셨나요?")
    if facts.phase == "DISCUSSION" and not facts.speeches_today(target) and len(facts.speeches_today()) >= 2:
        qs.append(f"{t}, 오늘은 왜 아무 말씀이 없으신가요?")
    if not qs and rng.random() < 0.3:  # 사실 기반 질문이 없을 때만 가끔 일반 질문
        qs.append(f"{t}, 지금 누구를 가장 의심하고 계신가요?")
    return rng.choice(qs) if qs else None
