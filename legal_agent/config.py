"""Centralized configuration using pydantic-settings."""

from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application-wide settings loaded from .env file."""

    # ─── LLM ────────────────────────────────────────────
    llm_mode: str = "deepseek"  # "deepseek" | "openai"
    llm_model_name: str = "deepseek-chat"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 2048

    deepseek_api_key: str = ""
    openai_api_key: str = ""

    # ─── Embeddings ─────────────────────────────────────
    embedding_mode: str = "local"  # "local" | "openai"
    embedding_model_name: str = "shibing624/text2vec-base-chinese"

    # ─── Splitting ──────────────────────────────────────
    chunk_size: int = 2048        # max chars per chunk (articles kept intact)
    chunk_overlap: int = 128       # overlap for long articles that need splitting

    # ─── Retrieval ──────────────────────────────────────
    retrieval_top_k: int = 3        # final documents returned to LLM
    hybrid_top_n: int = 10          # candidates from hybrid retrieval before reranking

    # ─── Re-ranker ──────────────────────────────────────
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_top_k: int = 5         # documents after reranking
    reranker_score_threshold: float = 0.01  # floor threshold (dynamic median*0.3 also applied)
    reranker_max_length: int = 512  # model fine-tuning length (faster inference)

    # ─── Paths ──────────────────────────────────────────
    chroma_persist_dir: str = "./data/chroma_db"
    pdf_path: str = "./Chinese-Laws/刑法.pdf"
    law_files_dir: str = "./Chinese-Laws"
    case_db_path: str = "./data/cases.db"

    # ─── Case Database ──────────────────────────────────
    case_max_references: int = 3         # max case judgments shown per query
    case_sample_size: int = 30_000       # target case count for import

    # ─── Case Semantic Matching (P0.1) ────────────────────
    case_semantic_enabled: bool = True    # enable semantic case fact search
    case_semantic_top_k: int = 5          # semantic matches per query
    case_facts_collection: str = "case_facts"  # Chroma collection name
    case_facts_truncate_chars: int = 768  # max chars per fact for embedding

    # ─── Knowledge Base ─────────────────────────────────
    kb_auto_refresh: bool = True              # 启用定时刷新
    kb_refresh_interval_minutes: int = 30     # 刷新间隔（分钟）
    kb_default_category: str = "刑事"          # 默认法律类别（仅摄入当前启用的类别）
    kb_collection_all: str = "law_all"        # 统一 collection 名称

    # 全领域法律类别（11 大类）
    kb_law_categories: list[str] = [
        "刑事", "民事", "行政", "经济", "商法", "宪法",
        "社会法", "诉讼与非诉讼程序法", "环境资源法", "军事法", "其他",
    ]
    # 领域分类器方法: "keyword" | "llm" | "hybrid"
    domain_classifier_method: str = "keyword"

    # 法律类别关键词映射（文件名/法律名关键词 → 类别）
    # 匹配规则：按关键词在文件名+法律名中的累计长度得分，最高分胜出
    # 约 200+ 关键词，覆盖 11 个法律大类
    law_category_keywords: dict[str, str] = {
        # ── 1. 刑事 (Criminal) ──
        "刑法": "刑事", "禁毒": "刑事", "反恐怖": "刑事",
        "反有组织犯罪": "刑事", "反洗钱": "刑事", "反电信网络诈骗": "刑事",
        "反间谍": "刑事", "国际刑事司法协助": "刑事", "预防未成年人犯罪": "刑事",
        "监狱": "刑事", "社区矫正": "刑事", "引渡": "刑事",
        "枪支管理": "刑事", "境外非政府组织": "刑事",
        "国家情报": "刑事", "海警": "刑事", "出入境": "刑事",
        "护照": "刑事", "消防救援衔": "刑事", "毒品": "刑事",
        # ── 2. 民事 (Civil) ──
        "民法典": "民事", "民事主体": "民事", "人格权": "民事",
        "侵权责任": "民事", "买卖合同": "民事", "租赁合同": "民事",
        "民间借贷": "民事", "农村土地承包": "民事", "涉外民事关系": "民事",
        "物权": "民事", "合同": "民事", "侵权": "民事",
        "婚姻": "民事", "继承": "民事", "收养": "民事", "担保": "民事",
        "房屋买卖": "民事", "拆迁": "民事", "物业": "民事",
        "肖像权": "民事", "名誉权": "民事", "隐私权": "民事",
        "损害赔偿": "民事", "知识产权": "民事",
        # ── 3. 行政 (Administrative) ──
        "行政许可": "行政", "行政处罚": "行政", "行政复议": "行政",
        "行政强制": "行政", "行政诉讼法": "行政", "国家赔偿": "行政",
        "治安管理": "行政", "道路交通安全": "行政", "政府信息": "行政",
        "信访": "行政", "行政协议": "行政", "行政裁决": "行政",
        "公务员": "行政", "监察": "行政", "审计": "行政",
        "统计": "行政", "档案": "行政", "测绘": "行政",
        "计量": "行政", "标准化": "行政", "出入境管理": "行政",
        "居民身份证": "行政", "消防": "行政", "突发事件应对": "行政",
        "卫生检疫": "行政", "语言文字": "行政", "密码": "行政",
        "数据安全": "行政", "网络安全": "行政", "海关": "行政",
        "邮政法": "行政", "民航": "行政", "航空": "行政",
        "铁路": "行政", "航道": "行政", "海上交通": "行政",
        "国境卫生": "行政", "国境卫生检疫": "行政",
        "进出境动植物检疫": "行政",
        # ── 4. 经济 (Economic) ──
        "证券": "经济", "保险": "经济", "银行": "经济",
        "信托": "经济", "票据": "经济", "期货": "经济",
        "证券投资": "经济", "税收": "经济", "税法": "经济",
        "增值税": "经济", "消费税": "经济", "企业所得税": "经济",
        "个人所得税": "经济", "契税": "经济", "资源税": "经济",
        "城市维护建设税": "经济", "烟叶税": "经济", "车船税": "经济",
        "车辆购置税": "经济", "船舶吨税": "经济", "耕地占用税": "经济",
        "环境保护税": "经济", "银行业监督": "经济", "商业银行": "经济",
        "外汇": "经济", "金融": "经济",
        "对外贸易": "经济", "政府采购": "经济", "烟草专卖": "经济",
        "预算法": "经济", "港口": "经济", "海关法": "经济",
        "海南自由贸易港": "经济", "进出口商品检验": "经济",
        "邮政法": "经济", "民用航空": "经济",
        "铁路法": "经济", "航道法": "经济",
        # ── 5. 商法 (Commercial) ──
        "公司": "商法", "企业": "商法", "合伙": "商法",
        "个人独资": "商法", "商标": "商法", "专利": "商法",
        "著作权": "商法", "反垄断": "商法", "反不正当竞争": "商法",
        "消费者权益": "商法", "产品质量": "商法", "广告": "商法",
        "招标": "商法", "拍卖": "商法", "招投标": "商法",
        "外商投资": "商法", "电子商务": "商法", "海商": "商法",
        "破产": "商法", "企业破产": "商法", "商业特许": "商法",
        "电子签名": "商法", "注册会计师": "商法", "资产评估": "商法",
        # ── 6. 宪法 (Constitutional) ──
        "宪法": "宪法", "立法": "宪法", "选举": "宪法",
        "民族区域自治": "宪法", "国旗": "宪法", "国徽": "宪法",
        "国歌": "宪法", "国家安全": "宪法",
        "外交": "宪法", "领事": "宪法", "国籍": "宪法",
        "游行示威": "宪法", "国家赔偿法": "宪法",
        # ── 7. 社会法 (Social) ──
        "劳动": "社会法", "劳动合同": "社会法", "社会保险": "社会法",
        "妇女权益保障": "社会法", "未成年人保护": "社会法",
        "残疾人保障": "社会法", "老年人权益保障": "社会法",
        "母婴保健": "社会法", "红十字": "社会法", "慈善": "社会法",
        "工会": "社会法", "就业促进": "社会法", "职业病防治": "社会法",
        "安全生产": "社会法", "矿山安全": "社会法", "特种设备": "社会法",
        "食品安全": "社会法", "药品管理": "社会法", "疫苗管理": "社会法",
        "精神卫生": "社会法", "献血": "社会法", "基本医疗卫生": "社会法",
        "家庭教育促进": "社会法", "反家庭暴力": "社会法", "退役军人保障": "社会法",
        "法律援助": "社会法", "教育法": "社会法", "教师法": "社会法",
        "旅游法": "社会法", "电影产业促进": "社会法", "科学技术普及": "社会法",
        "科学技术进步": "社会法", "非物质文化遗产": "社会法", "文物保护": "社会法",
        "反食品浪费": "社会法", "无障碍环境": "社会法", "民办教育促进": "社会法",
        "高等教育": "社会法", "职业教育": "社会法", "学位": "社会法",
        "粮食安全保障": "社会法", "畜牧": "社会法",
        # ── 8. 诉讼与非诉讼程序法 (Procedural) ──
        "刑事诉讼法": "诉讼与非诉讼程序法", "民事诉讼": "诉讼与非诉讼程序法",
        "行政诉讼": "诉讼与非诉讼程序法", "仲裁": "诉讼与非诉讼程序法",
        "海事诉讼": "诉讼与非诉讼程序法", "人民调解": "诉讼与非诉讼程序法",
        "公证": "诉讼与非诉讼程序法", "司法鉴定": "诉讼与非诉讼程序法",
        "劳动争议调解": "诉讼与非诉讼程序法",
        "农村土地承包经营纠纷调解": "诉讼与非诉讼程序法",
        # ── 9. 环境资源法 (Environmental) ──
        "环境保护": "环境资源法", "水污染防治": "环境资源法",
        "大气污染防治": "环境资源法", "森林": "环境资源法",
        "矿产资源": "环境资源法", "草原": "环境资源法",
        "野生动物保护": "环境资源法", "渔业": "环境资源法",
        "水土保持": "环境资源法", "防沙治沙": "环境资源法",
        "海洋环境保护": "环境资源法", "环境影响评价": "环境资源法",
        "噪声污染防治": "环境资源法", "固体废物污染": "环境资源法",
        "放射性污染防治": "环境资源法", "湿地保护": "环境资源法",
        "长江保护": "环境资源法", "黄河保护": "环境资源法",
        "青藏高原": "环境资源法", "黑土地保护": "环境资源法",
        "清洁生产促进": "环境资源法", "循环经济促进": "环境资源法",
        "海域": "环境资源法", "海岛保护": "环境资源法",
        "深海海底": "环境资源法", "能源": "环境资源法",
        "可再生能源": "环境资源法", "节约能源": "环境资源法",
        "核安全": "环境资源法", "生物安全": "环境资源法",
        "土地管理": "环境资源法", "水法": "环境资源法",
        "土壤污染防治": "环境资源法", "城乡规划": "环境资源法",
        "城市房地产管理": "环境资源法", "煤炭": "环境资源法",
        "电力": "环境资源法", "石油天然气管道": "环境资源法",
        "石油天然气": "环境资源法", "种子": "环境资源法",
        "防洪": "环境资源法", "防震减灾": "环境资源法",
        "气象": "环境资源法", "建筑": "环境资源法",
        "畜牧法": "环境资源法",
        # ── 10. 军事法 (Military) ──
        "国防法": "军事法", "兵役": "军事法", "军事设施保护": "军事法",
        "现役军官": "军事法", "预备役人员": "军事法",
        "国防教育": "军事法", "国防动员": "军事法", "国防交通": "军事法",
        "武装": "军事法", "军队": "军事法", "人民防空": "军事法",
    }

    # ─── Pipeline Routing ───────────────────────────────
    router_method: str = "hybrid"       # "keyword" | "llm" | "hybrid"
    max_agent_iterations: int = 2       # max retrieval loops for complex questions
    self_reflect_on_simple: bool = False  # enable self-reflect on simple path

    # ─── Risk Filter ────────────────────────────────────
    risk_filter_enabled: bool = True
    risk_input_guard: bool = True       # block dangerous queries
    risk_output_guard: bool = True      # add disclaimers, check citations

    # ─── Redis Cache ─────────────────────────────────────
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    redis_server_path: str = "C:/Redis/redis-server.exe"  # Windows native Redis
    redis_enabled: bool = True
    cache_l1_ttl: int = 900       # Full query: 15 min
    cache_l2_ttl: int = 1800      # Sub-query: 30 min
    cache_l3_ttl: int = 3600      # Embedding: 60 min

    # ─── Agent ──────────────────────────────────────────
    max_retries: int = 3

    # ─── Logging ────────────────────────────────────────
    verbose: bool = False

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


# Resolve relative paths against project root
ROOT_DIR = Path(__file__).resolve().parent.parent
settings = Settings()


def resolve_path(path: str) -> Path:
    """Resolve a config path relative to the project root."""
    p = Path(path)
    if p.is_absolute():
        return p
    return ROOT_DIR / p
