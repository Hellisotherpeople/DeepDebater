"""Comprehensive competitive debate format & cultural norm definitions.

Covers:
- US High School Policy (NSDA / NDCA / TOC — 8-3-5)
- US College Policy (NDT / CEDA — 9-3-6)
- HS Traditional Lincoln-Douglas (NSDA — 6-3-7-3-4-6-3)
- HS Circuit / Progressive Lincoln-Douglas (TOC — 6-3-7-3-4-6-3)
- College NFA Lincoln-Douglas (6-3-7-3-6-6-3)
- Public Forum Debate (NSDA / College PF — 4-4-3-4-4-3-3-3-3-2-2)
- Japan Academic English Policy (HEnDA / JDA / CoSDA — 6-3-6-3-4-4-4-4)
- Japanese-Language Policy Debate (NADE / ディベート甲子園 — 6-3-6-3-4-4-4-4)
- British Parliamentary (WUDC / Worlds / JPDU-BP — 8 x 7m)
- Asian Parliamentary (UADC / JPDU / WSDC — 6 x 7m)
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class DebateFormat:
    """Defines speech structure, exact time limits, pace norms, and judging paradigm."""

    id: str
    family: str  # "policy" | "ld" | "pf" | "parli"
    name: str
    description: str
    language: str = "en"  # "en" | "ja"
    steps: tuple[str, ...] = ()
    speech_times_sec: dict[str, int] = field(default_factory=dict)
    prep_time_sec: int = 480
    default_wpm: int = 165  # spoken words/min (or chars/min for ja when ja_cpm set)
    max_fair_wpm: int = 200
    allowed_offcase_types: tuple[str, ...] = (
        "topicality",
        "theory",
        "disadvantage",
        "counterplan",
        "kritik",
    )
    allow_spreading: bool = False
    use_evidence_cards: bool = True
    allow_extinction_leaps: bool = False
    delivery_style: str = ""
    judging_paradigm: str = ""
    terminology: dict[str, str] = field(default_factory=dict)
    prompt_addendum: str = ""

    def label(self, key: str, default: str = "") -> str:
        return self.terminology.get(key, default or key)

    def time_limit_sec(self, step: str) -> int:
        return self.speech_times_sec.get(step, 300)


# ---------------------------------------------------------------------------
# 1. US High School Policy Debate (NSDA / NDCA / TOC)
# ---------------------------------------------------------------------------

US_POLICY_HS = DebateFormat(
    id="us_policy_hs",
    family="policy",
    name="US High School Policy Debate (NSDA / NDCA / TOC)",
    description="Official 8-3-5 HS Policy (8m constructives, 3m CX, 5m rebuttals; 8m prep; spreading allowed).",
    language="en",
    steps=(
        "1AC", "CX of 1AC", "1NC", "CX of 1NC",
        "2AC", "CX of 2AC", "2NC", "CX of 2NC",
        "1NR", "1AR", "2NR", "2AR", "Judge Decision",
    ),
    speech_times_sec={
        "1AC": 480, "CX of 1AC": 180, "1NC": 480, "CX of 1NC": 180,
        "2AC": 480, "CX of 2AC": 180, "2NC": 480, "CX of 2NC": 180,
        "1NR": 300, "1AR": 300, "2NR": 300, "2AR": 300,
    },
    prep_time_sec=480,
    default_wpm=280,
    max_fair_wpm=360,
    allowed_offcase_types=("topicality", "theory", "disadvantage", "counterplan", "kritik"),
    allow_spreading=True,
    use_evidence_cards=True,
    allow_extinction_leaps=True,
    delivery_style="High-density HS national-circuit policy debate (280-350 WPM). Clear tags, cites, highlighted-only card reading, line-by-line refutation, and impact calculus.",
    judging_paradigm="Tabula rasa / tech-over-truth flow judge evaluating line-by-line refutation, risk of solvency, and impact comparison.",
    terminology={"aff": "Affirmative", "neg": "Negative", "plan": "Plan", "advantage": "Advantage", "disadvantage": "Disadvantage", "judge": "Judge"},
    prompt_addendum=(
        "FORMAT NORMS (US HS Policy — NSDA/NDCA/TOC, 8-3-5):\n"
        "- Full strategic freedom: T, Theory, DAs, CPs, Kritiks, and permutations are allowed.\n"
        "- Evidence MUST be verbatim full-article cards; ONLY highlighted (<mark>) text + tags/cites are read aloud.\n"
        "- Execute sharp line-by-line refutation, signposting, and impact calculus (magnitude, probability, timeframe)."
    ),
)

# ---------------------------------------------------------------------------
# 2. US College Policy Debate (NDT / CEDA)
# ---------------------------------------------------------------------------

US_POLICY_COLLEGE = DebateFormat(
    id="us_policy_college",
    family="policy",
    name="US College Policy Debate (NDT / CEDA)",
    description="Official 9-3-6 College Policy (9m constructives, 3m CX, 6m rebuttals; 10m prep; fast spreading).",
    language="en",
    steps=US_POLICY_HS.steps,
    speech_times_sec={
        "1AC": 540, "CX of 1AC": 180, "1NC": 540, "CX of 1NC": 180,
        "2AC": 540, "CX of 2AC": 180, "2NC": 540, "CX of 2NC": 180,
        "1NR": 360, "1AR": 360, "2NR": 360, "2AR": 360,
    },
    prep_time_sec=600,
    default_wpm=310,
    max_fair_wpm=380,
    allowed_offcase_types=("topicality", "theory", "disadvantage", "counterplan", "kritik"),
    allow_spreading=True,
    use_evidence_cards=True,
    allow_extinction_leaps=True,
    delivery_style="NDT/CEDA collegiate policy debate (300-380 WPM). Dense evidence comparison, sophisticated CP/DA/K/T strategy, strict flow coverage.",
    judging_paradigm="NDT/CEDA flow judge evaluating technical execution, evidence quality, solvency deficits, and comparative worlds.",
    terminology=US_POLICY_HS.terminology,
    prompt_addendum=(
        "FORMAT NORMS (US College Policy — NDT/CEDA, 9-3-6):\n"
        "- Full collegiate strategic depth: nuanced Counterplans (PICs, Consult, Process/Advantage CPs), "
        "Politics/Econ/Geopolitics DAs, Kritiks with well-developed alternatives/ROTB, Topicality, and Theory.\n"
        "- Strict verbatim evidence ethics: ZERO paraphrasing inside cards; ONLY highlighted words are spoken aloud."
    ),
)

# ---------------------------------------------------------------------------
# 3. HS Traditional Lincoln-Douglas (NSDA)
# ---------------------------------------------------------------------------

LD_HS = DebateFormat(
    id="ld_hs",
    family="ld",
    name="HS Lincoln-Douglas Debate — Traditional (NSDA)",
    description="1-on-1 value debate (6-3-7-3-4-6-3, 4m prep): Value, Value Criterion, Contentions, accessible pace (~165 WPM).",
    language="en",
    steps=("AC", "CX of AC", "NC", "CX of NC", "1AR", "NR", "2AR", "Judge Decision"),
    speech_times_sec={
        "AC": 360, "CX of AC": 180, "NC": 420, "CX of NC": 180,
        "1AR": 240, "NR": 360, "2AR": 180,
    },
    prep_time_sec=240,
    default_wpm=165,
    max_fair_wpm=200,
    allowed_offcase_types=("disadvantage",),
    allow_spreading=False,
    use_evidence_cards=True,
    allow_extinction_leaps=False,
    delivery_style="Persuasive, clear 1-on-1 philosophical and policy-grounded delivery (~165 WPM). NO spreading.",
    judging_paradigm="Traditional NSDA LD judge evaluating which debater best upholds the winning Value via the Value Criterion, weighing framework clash and evidence.",
    terminology={"aff": "Affirmative", "neg": "Negative", "judge": "Judge", "AC": "Affirmative Constructive (6 min)", "NC": "Negative Constructive (7 min)", "1AR": "First Affirmative Rebuttal (4 min)", "NR": "Negative Rebuttal (6 min)", "2AR": "Second Affirmative Rebuttal (3 min)"},
    prompt_addendum=(
        "FORMAT NORMS (HS Traditional Lincoln-Douglas — NSDA, 6-3-7-3-4-6-3):\n"
        "- 1-on-1 value-driven debate. Both sides MUST establish a clear Value (e.g., Justice, Morality, Human Rights) "
        "and a Value Criterion (e.g., Deontology, Utilitarianism, Structural Violence Mitigation) before Contentions.\n"
        "- Remember: NC is 7 minutes (presents Neg case AND directly refutes AC). 1AR is only 4 minutes (must be razor-sharp and efficient). "
        "NR is 6 minutes (final Neg speech — crystallize voting issues!). 2AR is 3 minutes (final Aff speech — no new arguments).\n"
        "- Speak clearly at ~165 WPM. NO spreading, NO policy plans/counterplans, NO obscure theory shells."
    ),
)

# ---------------------------------------------------------------------------
# 4. HS Circuit / Progressive Lincoln-Douglas (TOC)
# ---------------------------------------------------------------------------

LD_HS_CIRCUIT = DebateFormat(
    id="ld_hs_circuit",
    family="ld",
    name="HS Lincoln-Douglas Debate — Circuit / Progressive (TOC)",
    description="Progressive TOC LD (6-3-7-3-4-6-3, 4m prep): spreading, Plans, CPs, DAs, Kritiks, Theory allowed.",
    language="en",
    steps=("AC", "CX of AC", "NC", "CX of NC", "1AR", "NR", "2AR", "Judge Decision"),
    speech_times_sec=LD_HS.speech_times_sec,
    prep_time_sec=240,
    default_wpm=290,
    max_fair_wpm=350,
    allowed_offcase_types=("topicality", "theory", "disadvantage", "counterplan", "kritik"),
    allow_spreading=True,
    use_evidence_cards=True,
    allow_extinction_leaps=True,
    delivery_style="Fast TOC circuit LD (280-340 WPM). Combines rigorous ethical/philosophical frameworks with policy-style DAs, CPs, Kritiks, and Theory.",
    judging_paradigm="TOC circuit LD flow judge: tech > truth, evaluates framework vs policy/K clash, theory shells, and line-by-line efficiency (especially the 4-min 1AR).",
    terminology=LD_HS.terminology,
    prompt_addendum=(
        "FORMAT NORMS (HS Circuit / Progressive LD — TOC, 6-3-7-3-4-6-3):\n"
        "- Progressive LD norms apply: debaters may run philosophical frameworks (Kant, Rawls, Util, Phil) OR policy-style "
        "plans/advantages, plus DAs, CPs, Kritiks, and Theory (condo, PICs, disclosure).\n"
        "- 1AR is strictly 4 minutes against a 7-minute NC — prioritize ruthlessly and collapse cleanly in 2AR."
    ),
)

# ---------------------------------------------------------------------------
# 5. College NFA Lincoln-Douglas
# ---------------------------------------------------------------------------

LD_COLLEGE = DebateFormat(
    id="ld_college",
    family="ld",
    name="College NFA Lincoln-Douglas Debate",
    description="1-on-1 collegiate policy-style LD (6-3-7-3-6-6-3, 6m prep): stock issues, Plan, DA/CP, 6m 1AR.",
    language="en",
    steps=("AC", "CX of AC", "NC", "CX of NC", "1AR", "NR", "2AR", "Judge Decision"),
    speech_times_sec={
        "AC": 360, "CX of AC": 180, "NC": 420, "CX of NC": 180,
        "1AR": 360, "NR": 360, "2AR": 180,
    },
    prep_time_sec=360,
    default_wpm=210,
    max_fair_wpm=260,
    allowed_offcase_types=("topicality", "disadvantage", "counterplan"),
    allow_spreading=False,
    use_evidence_cards=True,
    allow_extinction_leaps=False,
    delivery_style="Brisk, clear collegiate policy persuasion (~200-230 WPM). NFA-LD explicitly discourages unreadable spreading.",
    judging_paradigm="NFA-LD judge evaluating stock issues (Harms, Inherency, Solvency, Topicality) and Net Benefits (Adv vs DA/CP) with strict communication clarity.",
    terminology={"aff": "Affirmative", "neg": "Negative", "plan": "Plan", "judge": "Judge", "AC": "Affirmative Constructive (6 min)", "NC": "Negative Constructive (7 min)", "1AR": "First Affirmative Rebuttal (6 min)", "NR": "Negative Rebuttal (6 min)", "2AR": "Second Affirmative Rebuttal (3 min)"},
    prompt_addendum=(
        "FORMAT NORMS (College NFA-LD, 6-3-7-3-6-6-3):\n"
        "- 1-on-1 policy debate: Affirmative defends a specific Plan with Harms, Inherency, Advantages, and Solvency.\n"
        "- Negative runs Topicality, Disadvantages, Counterplans, and On-Case attacks (NO Kritiks; clear persuasive delivery ~210 WPM)."
    ),
)

# ---------------------------------------------------------------------------
# 6. Public Forum Debate (HS & College PF — NSDA / TOC)
# ---------------------------------------------------------------------------

PF_HS = DebateFormat(
    id="pf_hs",
    family="pf",
    name="Public Forum Debate (NSDA / College PF)",
    description="2-on-2 accessible debate (4-4-3-4-4-3-3-3-3-2-2, 3m prep): Pro vs Con, 3 Crossfires, Summaries, Final Focus, no spreading.",
    language="en",
    steps=(
        "Pro Constructive",
        "Con Constructive",
        "Crossfire 1",
        "Pro Rebuttal",
        "Con Rebuttal",
        "Crossfire 2",
        "Pro Summary",
        "Con Summary",
        "Grand Crossfire",
        "Pro Final Focus",
        "Con Final Focus",
        "Judge Decision",
    ),
    speech_times_sec={
        "Pro Constructive": 240,
        "Con Constructive": 240,
        "Crossfire 1": 180,
        "Pro Rebuttal": 240,
        "Con Rebuttal": 240,
        "Crossfire 2": 180,
        "Pro Summary": 180,
        "Con Summary": 180,
        "Grand Crossfire": 180,
        "Pro Final Focus": 120,
        "Con Final Focus": 120,
    },
    prep_time_sec=180,
    default_wpm=170,
    max_fair_wpm=210,
    allowed_offcase_types=("disadvantage",),
    allow_spreading=False,
    use_evidence_cards=True,
    allow_extinction_leaps=False,
    delivery_style="Accessible, engaging, citizen-judge persuasive delivery (155-190 WPM). NO spreading, NO Plans, NO Counterplans, NO Kritiks.",
    judging_paradigm="Public Forum lay/flay judge evaluating clear real-world cost-benefit weighing (magnitude, probability, timeframe, scope) across Pro and Con contentions.",
    terminology={"aff": "Pro", "neg": "Con", "judge": "Judge"},
    prompt_addendum=(
        "FORMAT NORMS (Public Forum Debate — NSDA / College PF, 4-4-3-4-4-3-3-3-3-2-2):\n"
        "- Teams are Pro (affirms resolution as a general truth/policy) and Con (negates). NO specific fiat plans, NO counterplans, NO Kritiks, NO spreading.\n"
        "- Constructives (4 min): Present 2-3 clear Contentions backed by fresh 2024-2026 empirical evidence and a brief Framework.\n"
        "- Crossfires (3 min each): BOTH sides ask and answer questions back-and-forth politely.\n"
        "- Rebuttals (4 min): Directly attack opponent's contentions and frontline.\n"
        "- Summaries (3 min): Collapse to 1-2 winning voters, extend defense/offense, and begin comparative weighing.\n"
        "- Final Focus (2 min): Zero new arguments! Crystallize why your side wins the key voting issues."
    ),
)

# ---------------------------------------------------------------------------
# 7. Japan Academic English Policy Debate (HEnDA / JDA / CoSDA)
# ---------------------------------------------------------------------------

JAPAN_POLICY_EN = DebateFormat(
    id="japan_policy_en",
    family="policy",
    name="Japan Academic English Policy Debate (HEnDA / JDA / CoSDA)",
    description="Japanese intercollegiate & HS academic English policy (6-3-6-3-4-4-4-4): no 2AC/2NC, no spreading, AD vs DA weighing.",
    language="en",
    steps=(
        "1AC", "CX of 1AC", "1NC", "CX of 1NC",
        "1NR", "1AR", "2NR", "2AR", "Judge Decision",
    ),
    speech_times_sec={
        "1AC": 360, "CX of 1AC": 180, "1NC": 360, "CX of 1NC": 180,
        "1NR": 240, "1AR": 240, "2NR": 240, "2AR": 240,
    },
    prep_time_sec=360,
    default_wpm=150,
    max_fair_wpm=175,
    allowed_offcase_types=("disadvantage", "counterplan", "topicality"),
    allow_spreading=False,
    use_evidence_cards=True,
    allow_extinction_leaps=False,
    delivery_style="Polite, crystal-clear academic English at conversational speed (~145-165 WPM). NO spreading. Explicit structural signposting.",
    judging_paradigm="Japanese academic policy debate judge (HEnDA / JDA / CoSDA). Compares Net Advantages (AD) vs Net Disadvantages (DA) strictly on realistic magnitude, probability, timeframe, and verified evidence.",
    terminology={"aff": "Affirmative", "neg": "Negative", "plan": "Plan", "advantage": "Advantage (AD)", "disadvantage": "Disadvantage (DA)", "judge": "Judge"},
    prompt_addendum=(
        "FORMAT NORMS (Japan Academic English Policy Debate — HEnDA / JDA / CoSDA, 6-3-6-3-4-4-4-4):\n"
        "- Speech order: 1AC -> CX -> 1NC -> CX -> 1NR -> 1AR -> 2NR -> 2AR (NO 2AC or 2NC).\n"
        "- Polite, crystal-clear academic English at ~150 WPM. NEVER spread or use US circuit jargon.\n"
        "- Focus on realistic Advantages (AD: Inherency, Importance/Harms, Solvency) vs Disadvantages (DA: Uniqueness, Link, Seriousness/Impact) "
        "and optional realistic Counterplans. NO Kritiks, NO Theory/Condo shells, NO implausible extinction leaps."
    ),
)

# ---------------------------------------------------------------------------
# 8. Japanese-Language Policy Debate (NADE / ディベート甲子園)
# ---------------------------------------------------------------------------

JAPAN_NADE_JA = DebateFormat(
    id="japan_nade_ja",
    family="policy",
    name="日本語ポリシーディベート (NADE / ディベート甲子園)",
    description="Japanese-language academic policy debate (全国中学・高校ディベート選手権 / NADE norms: 6-3-6-3-4-4-4-4), entirely in Japanese.",
    language="ja",
    steps=(
        "1AC", "CX of 1AC", "1NC", "CX of 1NC",
        "1NR", "1AR", "2NR", "2AR", "Judge Decision",
    ),
    speech_times_sec={
        "1AC": 360, "CX of 1AC": 180, "1NC": 360, "CX of 1NC": 180,
        "1NR": 240, "1AR": 240, "2NR": 240, "2AR": 240,
    },
    prep_time_sec=360,
    default_wpm=320,   # Japanese characters per minute (natural clear NADE pace)
    max_fair_wpm=380,
    allowed_offcase_types=("disadvantage", "counterplan"),
    allow_spreading=False,
    use_evidence_cards=True,
    allow_extinction_leaps=False,
    delivery_style="丁寧で明快な日本語（です・ます調、約320文字/分）。早口（スプレッド）禁止。明確なサインポスティング。",
    judging_paradigm="NADE（全国教室ディベート連盟）公式基準に基づく審判。フローシート上でメリットとデメリットを比較衡量し、証拠の信頼性と論理の厳密性を重視して判定する。",
    terminology={
        "aff": "肯定側", "neg": "否定側", "plan": "プラン",
        "advantage": "メリット", "disadvantage": "デメリット", "judge": "審判",
        "1AC": "肯定側立論", "CX of 1AC": "否定側質疑（肯定側立論に対して）",
        "1NC": "否定側立論", "CX of 1NC": "肯定側質疑（否定側立論に対して）",
        "1NR": "否定側第一反駁", "1AR": "肯定側第一反駁",
        "2NR": "否定側第二反駁", "2AR": "肯定側第二反駁",
        "Judge Decision": "審判講評・判定",
    },
    prompt_addendum=(
        "FORMAT NORMS (日本語ポリシーディベート / NADE・ディベート甲子園, 6-3-6-3-4-4-4-4):\n"
        "- すべての議論・タグ・プラン・質疑・反駁・審判講評を自然で論理的な日本語（です・ます調）で出力すること。\n"
        "- 構成：肯定側立論(6分) → 質疑(3分) → 否定側立論(6分) → 質疑(3分) → 否定側第一反駁(4分) → 肯定側第一反駁(4分) → 否定側第二反駁(4分) → 肯定側第二反駁(4分) → 審判講評。\n"
        "- 肯定側はプランとメリット（内因性・発生過程・重要性・解決性）、否定側はデメリット（固有性・発生過程・深刻性）または現実的なカウンタープランとメリット反論を展開。\n"
        "- クリティーク・セオリー・非現実的な人類滅亡インパクト・早口は禁止。"
    ),
)

# ---------------------------------------------------------------------------
# 9. British Parliamentary (WUDC / Worlds / JPDU-BP)
# ---------------------------------------------------------------------------

BP_WORLDS = DebateFormat(
    id="bp_worlds",
    family="parli",
    name="British Parliamentary Debate (WUDC / Worlds / JPDU-BP)",
    description="4-team, 8-speech BP (OG/OO/CG/CO: PM, LO, DPM, DLO, MG, MO, GW, OW — 7m each) with POIs and 1st-4th ranking.",
    language="en",
    steps=("PM", "LO", "DPM", "DLO", "MG", "MO", "GW", "OW", "Judge Decision"),
    speech_times_sec={s: 420 for s in ("PM", "LO", "DPM", "DLO", "MG", "MO", "GW", "OW")},
    prep_time_sec=900,
    default_wpm=165,
    max_fair_wpm=200,
    allowed_offcase_types=(),
    allow_spreading=False,
    use_evidence_cards=False,
    allow_extinction_leaps=False,
    delivery_style="Eloquent, analytical WUDC/Worlds parliamentary rhetoric (~165 WPM) with 1-2 brief Points of Information (POIs).",
    judging_paradigm="WUDC British Parliamentary adjudicator ranking all 4 teams (1st to 4th: OG, OO, CG, CO) on comparative persuasiveness, unique Closing-half extensions, and clash.",
    terminology={"aff": "Government", "neg": "Opposition", "judge": "Chair Adjudicator"},
    prompt_addendum=(
        "FORMAT NORMS (British Parliamentary — WUDC / Worlds / JPDU-BP, 4 teams x 7 min):\n"
        "- Opening Government (PM, DPM) vs Opening Opposition (LO, DLO) vs Closing Government (MG, GW) vs Closing Opposition (MO, OW).\n"
        "- MG and MO MUST bring distinct, non-derivative extensions that outperform their Opening half without knifing them.\n"
        "- GW and OW (Whips) must NOT introduce new constructive arguments; crystallize clashes and prove why Closing beat Opening and the opposite bench.\n"
        "- Judge ranks all 4 teams 1st through 4th with explicit comparative calls (OG vs CG, OO vs CO, Gov vs Opp)."
    ),
)

# ---------------------------------------------------------------------------
# 10. Asian Parliamentary (UADC / JPDU / WSDC)
# ---------------------------------------------------------------------------

ASIAN_PARLI = DebateFormat(
    id="asian_parli",
    family="parli",
    name="Asian Parliamentary Debate (UADC / JPDU / WSDC)",
    description="3-on-3 parliamentary (6 x 7m speeches: PM, LO, DPM, DLO, Opp Whip, Gov Whip + Adjudicator) with POIs.",
    language="en",
    steps=("PM", "LO", "DPM", "DLO", "Opp Whip", "Gov Whip", "Judge Decision"),
    speech_times_sec={s: 420 for s in ("PM", "LO", "DPM", "DLO", "Opp Whip", "Gov Whip")},
    prep_time_sec=900,
    default_wpm=165,
    max_fair_wpm=200,
    allowed_offcase_types=(),
    allow_spreading=False,
    use_evidence_cards=False,
    allow_extinction_leaps=False,
    delivery_style="Persuasive, structured parliamentary delivery (~165 WPM) with 1-2 brief POIs and real-world 2024-2026 examples.",
    judging_paradigm="Ordinary intelligent voter / JPDU & WSDC adjudicator evaluating Matter, Manner, and Method.",
    terminology={"aff": "Government", "neg": "Opposition", "judge": "Adjudicator"},
    prompt_addendum=(
        "FORMAT NORMS (Asian Parliamentary — UADC / JPDU / WSDC, 6 x 7 min):\n"
        "- Government (PM, DPM, Gov Whip) vs Opposition (LO, DLO, Opp Whip).\n"
        "- No verbatim policy card reading or spreading. Use clear causal mechanisms, principled framing, and real 2024-2026 examples.\n"
        "- Whips do NOT add new constructive arguments; they crystallize clashes and weigh. Include 1-2 brief '[POI]: ...' exchanges."
    ),
)


FORMATS: dict[str, DebateFormat] = {
    US_POLICY_HS.id: US_POLICY_HS,
    US_POLICY_COLLEGE.id: US_POLICY_COLLEGE,
    LD_HS.id: LD_HS,
    LD_HS_CIRCUIT.id: LD_HS_CIRCUIT,
    LD_COLLEGE.id: LD_COLLEGE,
    PF_HS.id: PF_HS,
    JAPAN_POLICY_EN.id: JAPAN_POLICY_EN,
    JAPAN_NADE_JA.id: JAPAN_NADE_JA,
    BP_WORLDS.id: BP_WORLDS,
    ASIAN_PARLI.id: ASIAN_PARLI,
}

_ALIASES: dict[str, str] = {
    "us": "us_policy_college",
    "us_policy": "us_policy_college",
    "policy": "us_policy_college",
    "ndt": "us_policy_college",
    "ceda": "us_policy_college",
    "college_policy": "us_policy_college",
    "hs_policy": "us_policy_hs",
    "ndca": "us_policy_hs",
    "nsda_policy": "us_policy_hs",
    "ld": "ld_hs",
    "hs_ld": "ld_hs",
    "ld_trad": "ld_hs",
    "ld_prog": "ld_hs_circuit",
    "ld_toc": "ld_hs_circuit",
    "circuit_ld": "ld_hs_circuit",
    "nfa_ld": "ld_college",
    "college_ld": "ld_college",
    "pf": "pf_hs",
    "public_forum": "pf_hs",
    "pf_college": "pf_hs",
    "hs_pf": "pf_hs",
    "japan": "japan_policy_en",
    "japan_en": "japan_policy_en",
    "henda": "japan_policy_en",
    "jda": "japan_policy_en",
    "cosda": "japan_policy_en",
    "japan_ja": "japan_nade_ja",
    "nade": "japan_nade_ja",
    "ja": "japan_nade_ja",
    "japanese": "japan_nade_ja",
    "koshien": "japan_nade_ja",
    "bp": "bp_worlds",
    "worlds": "bp_worlds",
    "wudc": "bp_worlds",
    "british_parliamentary": "bp_worlds",
    "parliamentary": "asian_parli",
    "parli": "asian_parli",
    "jpdu": "asian_parli",
    "wsdc": "asian_parli",
    "uadc": "asian_parli",
}


def get_format(format_id: str) -> DebateFormat:
    """Look up a debate format by ID or common circuit alias."""
    key = (format_id or "us_policy_college").strip().lower().replace("-", "_")
    resolved = _ALIASES.get(key, key)
    if resolved not in FORMATS:
        valid = ", ".join(sorted(FORMATS))
        raise ValueError(f"Unknown debate format '{format_id}'. Valid formats: {valid}")
    return FORMATS[resolved]


def list_formats() -> list[DebateFormat]:
    return list(FORMATS.values())
