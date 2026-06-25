"""Domain classifier: identify legal domains in user questions.

Fast keyword-based pre-filter, LLM-based for ambiguous cases.
Returns one or more law categories for targeted retrieval.

Two-stage approach:
  Stage 1: Fast keyword matching against domain-specific patterns.
  Stage 2: LLM-based for ambiguous or multi-domain queries (fallback).

Usage:
    classifier = DomainClassifier(llm=some_llm)
    scores = classifier.classify("工伤认定标准是什么？")
    # → {"社会法": 0.9, "诉讼与非诉讼程序法": 0.3}
"""

from __future__ import annotations

import logging
from langchain_core.language_models import BaseChatModel

logger = logging.getLogger(__name__)

# ── Domain keyword patterns ─────────────────────────────────────
# Each domain maps to a list of keyword phrases. Longer phrases
# contribute more weight (score = cumulative matched keyword length).

_DOMAIN_PATTERNS: dict[str, list[str]] = {
    "刑事": [
        "犯罪", "罪", "判刑", "量刑", "刑罚", "死刑", "无期",
        "有期徒刑", "盗窃", "抢劫", "杀人", "故意伤害", "诈骗",
        "贪污", "受贿", "毒品", "贩毒", "走私", "赌博", "正当防卫",
        "防卫过当", "累犯", "自首", "立功", "共犯", "未遂", "中止",
        "刑事拘留", "逮捕", "取保候审", "缓刑", "假释", "罪名",
        "刑事", "黑社会", "寻衅滋事", "交通肇事", "危险驾驶",
    ],
    "民事": [
        "合同", "违约", "侵权", "赔偿", "债权", "债务", "物权",
        "婚姻", "离婚", "继承", "遗产", "收养", "担保", "抵押",
        "买卖", "租赁", "借贷", "劳务", "不当得利", "无因管理",
        "肖像权", "名誉权", "隐私权", "人格权", "民事",
        "欠钱", "还钱", "借款", "欠款", "房东", "租客", "房租",
        "房产", "过户", "彩礼", "抚养权", "赡养", "扶养",
    ],
    "行政": [
        "行政", "处罚", "许可", "复议", "强制", "国家赔偿",
        "治安", "交通违章", "罚款", "吊销", "行政拘留",
        "信息公开", "信访", "城管", "拆迁补偿", "征收",
        "征地", "行政许可", "行政审批",
    ],
    "经济": [
        "证券", "股票", "基金", "期货", "保险", "银行", "贷款",
        "信托", "票据", "税收", "税", "纳税", "增值税", "金融",
        "外汇", "利率", "融资", "理财", "信用卡", "征信",
    ],
    "商法": [
        "公司", "股东", "股权", "董事", "商标", "专利", "著作权",
        "版权", "垄断", "不正当竞争", "消费者", "广告", "招标",
        "拍卖", "破产", "清算", "上市", "商业", "企业",
        "合伙", "个体户", "法人", "注册资本",
    ],
    "宪法": [
        "宪法", "公民权利", "基本权利", "选举", "立法", "民族",
        "国旗", "国徽", "国歌", "言论自由", "人权",
    ],
    "社会法": [
        "劳动", "工资", "社保", "工伤", "失业", "养老", "劳动合同",
        "加班", "辞职", "辞退", "女职工", "未成年人", "残疾人",
        "妇女", "社会保险", "职业病", "安全生产", "食品安全",
        "劳动仲裁", "公积金", "产假", "年假", "最低工资",
        "试用期", "劳务派遣",
    ],
    "诉讼与非诉讼程序法": [
        "诉讼", "起诉", "上诉", "申诉", "仲裁", "调解", "管辖",
        "证据", "时效", "执行", "复议", "程序", "审理",
        "庭审", "判决", "裁定", "起诉状", "答辩", "代理",
        "律师", "法律援助", "司法", "庭审直播",
    ],
    "环境资源法": [
        "环境", "污染", "排放", "生态", "自然保护", "森林", "矿产",
        "水污染", "大气", "噪声", "固体废物", "土地", "环保",
        "绿化", "节能", "减排", "碳排放", "新能源", "光伏",
    ],
    "军事法": [
        "军事", "国防", "兵役", "军队", "军人", "武装", "参军",
        "服役", "退伍", "军婚", "军事设施",
    ],
}


class DomainClassifier:
    """Classify user questions into one or more legal domains.

    Two-stage approach:
      Stage 1: Fast keyword matching — cumulative keyword-length scoring.
      Stage 2: LLM-based fallback for ambiguous or low-confidence results.

    Usage:
        classifier = DomainClassifier(llm=some_llm)
        scores = classifier.classify("工伤认定标准")  # {"社会法": 0.9}
    """

    def __init__(self, llm: BaseChatModel | None = None):
        self._llm = llm

    # ── Stage 1: Keyword matching ────────────────────────────

    def classify_keyword(self, query: str) -> dict[str, float]:
        """Fast keyword-based domain classification.

        Returns dict of {category: normalized_score}. Scores are
        normalized to [0, 1] with the highest-scoring domain at 1.0.
        """
        scores: dict[str, float] = {}
        for domain, keywords in _DOMAIN_PATTERNS.items():
            score = 0.0
            for kw in keywords:
                if kw in query:
                    score += len(kw) * 1.0
            if score > 0:
                scores[domain] = score

        if not scores:
            return {"其他": 0.3}

        # Normalize by max score
        max_score = max(scores.values())
        return {k: v / max_score for k, v in scores.items()}

    # ── Stage 2: LLM fallback ────────────────────────────────

    def classify_llm(self, query: str) -> dict[str, float]:
        """LLM-based domain classification for ambiguous cases.

        Returns dict of {category: 1.0} for matched domains.
        Falls back to {"其他": 1.0} on failure.
        """
        if not self._llm:
            return {"其他": 1.0}

        from langchain_core.messages import SystemMessage, HumanMessage

        system = (
            "你是中国法律分类专家。判断用户问题涉及哪些法律领域。\n\n"
            "可选领域：刑事、民事、行政、经济、商法、宪法、"
            "社会法、诉讼与非诉讼程序法、环境资源法、军事法、其他\n\n"
            "规则：\n"
            "1. 一个问题可能涉及多个领域\n"
            "2. 如果无法判断，返回'其他'\n"
            "3. 只返回领域名称，每行一个，按相关性从高到低排序，最多3个\n"
        )

        try:
            response = self._llm.invoke([
                SystemMessage(content=system),
                HumanMessage(content=f"用户问题：{query}\n\n请分类："),
            ])
            content = response.content.strip()
            # Parse domain names from response
            valid_domains = set(_DOMAIN_PATTERNS.keys()) | {"其他"}
            domains = [
                line.strip() for line in content.split("\n")
                if line.strip() in valid_domains
            ]
            return {d: 1.0 for d in domains[:3]} if domains else {"其他": 1.0}
        except Exception:
            logger.exception("Domain classifier LLM fallback failed")
            return {"其他": 1.0}

    # ── Combined classification ──────────────────────────────

    def classify(
        self,
        query: str,
        method: str = "hybrid",
    ) -> dict[str, float]:
        """Classify a question into legal domains.

        Args:
            query: User's question text.
            method: "keyword" (fast only), "llm" (LLM only), or
                    "hybrid" (keyword first; LLM fallback when ambiguous).

        Returns:
            Dict of {domain_name: confidence_score} sorted by score desc.
        """
        keyword_scores = self.classify_keyword(query)

        if method == "keyword":
            return keyword_scores

        if method == "hybrid":
            # Determine if keyword result is decisive enough
            sorted_scores = sorted(
                keyword_scores.items(), key=lambda x: -x[1],
            )
            if sorted_scores:
                top_domain, top_score = sorted_scores[0]
                # Decisive: top score > 0.6 and clear gap to second
                if top_score > 0.6:
                    if len(sorted_scores) == 1 or (
                        sorted_scores[1][1] < top_score - 0.2
                    ):
                        return keyword_scores

            # Ambiguous → LLM fallback
            llm_scores = self.classify_llm(query)
            # Merge: LLM primary, but boost domains also matched by keyword
            merged = dict(llm_scores)
            for domain, score in keyword_scores.items():
                if domain in merged:
                    merged[domain] = max(merged[domain], score * 0.3 + 0.7)
            return merged

        # method == "llm"
        return self.classify_llm(query)

    def primary_domains(
        self,
        query: str,
        method: str = "hybrid",
        threshold: float = 0.4,
    ) -> list[str]:
        """Return only the primary domains (above confidence threshold).

        Convenience wrapper around classify().
        """
        scores = self.classify(query, method=method)
        domains = [
            d for d, s in sorted(scores.items(), key=lambda x: -x[1])
            if s >= threshold
        ]
        return domains if domains else ["其他"]
