# -*- coding: utf-8 -*-
"""
系统配置和环境设置模块

负责加载配置文件、设置环境变量和系统初始化
"""

import os
import json
import streamlit as st

# 设置HuggingFace国内镜像站点，加速模型下载
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 加载阿里百炼配置文件
def load_ali_bailian_config():
    """
    从配置文件加载阿里百炼API凭证
    如果配置文件存在且包含有效凭证，则设置环境变量
    """
    config_path = "ali_bailian_config.json"
    if os.path.exists(config_path):
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
                # 检查并设置有效的API凭证
                if 'access_id' in config and 'access_key' in config:
                    access_id = config['access_id']
                    access_key = config['access_key']
                    # 确保不是模板值
                    if not access_id.startswith('your_') and not access_key.startswith('your_'):
                        os.environ["ALI_BAILIAN_ACCESS_ID"] = access_id
                        os.environ["ALI_BAILIAN_ACCESS_KEY"] = access_key
        except Exception as e:
            print(f"加载阿里百炼配置文件失败: {e}")

# 创建必要的目录结构
def create_required_directories():
    """
    创建系统运行所需的目录结构
    - data/uploads: 存储上传的PDF文件
    - chroma_db: 存储向量数据库
    - model_cache: 存储嵌入模型（在创建向量存储时创建）
    """
    os.makedirs("data", exist_ok=True)
    os.makedirs("data/uploads", exist_ok=True)
    os.makedirs("chroma_db", exist_ok=True)

# 初始化Streamlit页面配置
def setup_streamlit_page():
    """设置Streamlit页面配置"""
    st.set_page_config(
        page_title="基于GraphRAG的知识库",
        page_icon="🧠",
        layout="wide"
    )

# 初始化会话状态
def initialize_session_state():
    """
    初始化会话状态变量
    会话状态用于在页面之间保持数据和应用状态
    """
    if 'documents' not in st.session_state:
        st.session_state.documents = []  # 存储处理后的文档片段
    if 'graph' not in st.session_state:
        st.session_state.graph = None  # 知识图谱
    if 'vector_store' not in st.session_state:
        st.session_state.vector_store = None  # 向量存储
    if 'qa_chain' not in st.session_state:
        st.session_state.qa_chain = None  # QA链实例
    if 'selected_model' not in st.session_state:
        st.session_state.selected_model = "阿里百炼"  # 默认模型
    if "current_page" not in st.session_state:
        st.session_state.current_page = "📄 文档上传"

# 系统常量配置
SYSTEM_CONFIG = {
    "MAX_FILES": 3,
    "MAX_FILE_SIZE_MB": 10,
    "MAX_PAGES": 50,
    "MAX_CHUNKS": 200,
    "CHUNK_SIZE": 800,
    "CHUNK_OVERLAP": 200,
    "MAX_DOCS": 50,
    "MAX_RELATIONS": 2000,
    "MAX_ENTITIES": 800,
    "MIN_ENTITY_LENGTH": 2,
    "MAX_ENTITY_LENGTH": 100,
    "CONFIDENCE_THRESHOLD": 0.5,
    "VECTOR_DB_PATH": "chroma_db",
    "VECTOR_STORE_BATCH_SIZE": 100
}


def load_ali_bailian_config(config_file="ali_bailian_config.json"):
    """
    加载阿里百炼API配置
    
    Args:
        config_file: 配置文件路径
    
    Returns:
        包含API凭证的字典，如果配置文件不存在或无效则返回None
    """
    import os
    import json
    
    try:
        if not os.path.exists(config_file):
            # 创建配置文件模板
            template = {
                "access_id": "your_access_id_here",
                "access_key": "your_access_key_here",
                "model": "qwen-turbo",
                "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1"
            }
            with open(config_file, 'w', encoding='utf-8') as f:
                json.dump(template, f, ensure_ascii=False, indent=2)
            return None
        
        with open(config_file, 'r', encoding='utf-8') as f:
            config = json.load(f)
        
        # 验证必要的配置项
        required_fields = ['access_id', 'access_key']
        for field in required_fields:
            if field not in config or config[field].startswith('your_'):
                return None
        
        # 设置默认值
        config.setdefault('model', 'qwen-turbo')
        config.setdefault('base_url', 'https://dashscope.aliyuncs.com/compatible-mode/v1')
        
        return config
    except Exception as e:
        # 如果发生错误，返回None
        return None