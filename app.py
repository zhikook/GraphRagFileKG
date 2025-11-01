# -*- coding: utf-8 -*-
"""
上市公司财务文档分析系统主程序

主程序，负责集成各个模块，提供用户界面和业务流程控制
"""

import streamlit as st
import gc

# 导入模块化的组件
from modules.config import SYSTEM_CONFIG, initialize_session_state, create_required_directories, load_ali_bailian_config
from modules.document_processor import process_pdfs, chunk_text
from modules.knowledge_graph import extract_entities_relations, visualize_graph
from modules.vector_store import create_vector_store
from modules.qa_chain import create_qa_chain

# 主程序入口
def main():
    """
    主程序入口函数
    """
    # 1. 初始化系统
    try:
        # 创建必要的目录
        create_required_directories()
        
        # 配置Streamlit页面
        st.set_page_config(
            page_title="上市公司财务文档分析系统",
            page_icon="📊",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        # 初始化会话状态
        initialize_session_state()
        
        # 添加页面样式
        st.markdown("""
        <style>
            .main-header {
                color: #2c3e50;
                font-size: 2.5rem;
                font-weight: bold;
                margin-bottom: 1rem;
            }
            .sub-header {
                color: #34495e;
                font-size: 1.5rem;
                margin-bottom: 0.5rem;
            }
            .info-box {
                background-color: #f8f9fa;
                border-left: 4px solid #3498db;
                padding: 1rem;
                margin-bottom: 1rem;
            }
            .success-box {
                background-color: #e8f8f5;
                border-left: 4px solid #2ecc71;
                padding: 1rem;
                margin-bottom: 1rem;
            }
        </style>
        """, unsafe_allow_html=True)
    except Exception as e:
        st.error(f"系统初始化失败: {e}")
        return
    
    # 2. 会话状态已经在init_session_state中初始化
    
    # 3. 创建侧边栏导航
    with st.sidebar:
        st.title("导航菜单")
        
        # 页面导航
        pages = ["文档上传", "知识图谱", "智能问答"]
        st.session_state.current_page = st.radio(
            "选择功能",
            pages,
            index=pages.index(st.session_state.current_page) if st.session_state.current_page in pages else 0
        )
        
        # 模型配置选项
        st.markdown("---")
        st.header("模型配置")
        
        # LLM类型选择
        llm_type = st.selectbox(
            "语言模型类型",
            ["阿里百炼"],
            help="当前仅支持阿里百炼模型"
        )
        st.session_state.llm_type = llm_type
        
        # 阿里百炼配置
        if llm_type == "阿里百炼":
            st.markdown("### 阿里百炼配置")
            # 尝试加载配置
            bailian_config = load_ali_bailian_config()
            if bailian_config:
                st.success("阿里百炼配置加载成功")
                # 掩码显示部分信息
                access_id = bailian_config.get("access_id", "")
                if access_id:
                    masked_id = f"{access_id[:4]}****{access_id[-4:]}"
                    st.info(f"已配置的Access ID: {masked_id}")
                # 允许用户上传新的配置文件
                uploaded_config = st.file_uploader("上传阿里百炼配置文件", type=["json"])
                if uploaded_config:
                    try:
                        import json
                        config_data = json.load(uploaded_config)
                        # 验证并保存配置
                        with open("ali_bailian_config.json", "w", encoding="utf-8") as f:
                            json.dump(config_data, f, ensure_ascii=False, indent=2)
                        st.success("配置文件已更新，页面将自动刷新")
                        # 重新加载配置
                        bailian_config = load_ali_bailian_config()
                    except Exception as e:
                        st.error(f"配置文件解析失败: {e}")
            else:
                st.warning("未找到阿里百炼配置文件，请上传配置文件")
                uploaded_config = st.file_uploader("上传阿里百炼配置文件", type=["json"])
                if uploaded_config:
                    try:
                        import json
                        config_data = json.load(uploaded_config)
                        # 验证必要字段
                        required_fields = ['access_id', 'access_key']
                        for field in required_fields:
                            if field not in config_data:
                                st.error(f"配置文件缺少必要字段: {field}")
                                bailian_config = None
                                break
                        else:
                            # 设置默认值
                            config_data.setdefault('model', 'qwen-turbo')
                            config_data.setdefault('base_url', 'https://dashscope.aliyuncs.com/compatible-mode/v1')
                            # 保存配置
                            with open("ali_bailian_config.json", "w", encoding="utf-8") as f:
                                json.dump(config_data, f, ensure_ascii=False, indent=2)
                            st.success("配置文件已保存，页面将自动刷新")
                            bailian_config = config_data
                    except Exception as e:
                        st.error(f"配置文件解析失败: {e}")
                
                # 提供手动输入选项
                if not bailian_config:
                    st.markdown("或者手动输入配置：")
                    manual_access_id = st.text_input("Access ID")
                    manual_access_key = st.text_input("Access Key", type="password")
                    if st.button("保存手动配置"):
                        if manual_access_id and manual_access_key:
                            config_data = {
                                "access_id": manual_access_id,
                                "access_key": manual_access_key,
                                "model": "qwen-turbo",
                                "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1"
                            }
                            with open("ali_bailian_config.json", "w", encoding="utf-8") as f:
                                json.dump(config_data, f, ensure_ascii=False, indent=2)
                            st.success("手动配置已保存，页面将自动刷新")
                            bailian_config = load_ali_bailian_config()
                        else:
                            st.error("请填写完整的Access ID和Access Key")
        
        # 内存优化选项
        st.checkbox("启用内存优化", value=True, key="memory_optimization",
                   help="启用后将限制处理的文档数量和大小")
        
        # 清除缓存按钮
        if st.button("清除所有缓存", type="secondary"):
            st.session_state.uploaded_files = None
            st.session_state.documents = []
            st.session_state.graph = None
            st.session_state.vector_store = None
            st.session_state.qa_chain = None
            gc.collect()
            st.success("缓存已清除")
            st.rerun()
        
        # 系统信息
        st.markdown("---")
        st.caption("上市公司财务文档分析系统 v1.0")
    
    # 4. 主页面内容
    st.header("上市公司财务文档分析系统", anchor="main-header")
    
    # 页面路由
    if st.session_state.current_page == "文档上传":
        show_document_upload_page()
    elif st.session_state.current_page == "知识图谱":
        show_knowledge_graph_page()
    elif st.session_state.current_page == "智能问答":
        show_qa_page()
    
    # 5. 页脚
    st.markdown("---")
    st.caption("© 2024 上市公司财务文档分析系统 - 专业的财务报告分析工具")

def show_document_upload_page():
    """
    文档上传页面
    """
    st.subheader("📁 文档上传与处理", anchor="upload-header")
    
    # 上传区域
    uploaded_files = st.file_uploader(
        "上传PDF文档",
        type="pdf",
        accept_multiple_files=False,
        help="请上传PDF格式的财务文档"
    )
    
    if uploaded_files:
        st.session_state.uploaded_files = uploaded_files
        
        # 显示文件信息
        st.info(f"📄 已上传文件: {uploaded_files.name}")
        st.info(f"📏 文件大小: {uploaded_files.size / (1024 * 1024):.2f} MB")
        
        # 处理按钮
        if st.button("🔄 开始处理文档", type="primary"):
            with st.spinner("正在处理文档..."):
                # 1. 重置会话状态
                st.session_state.pdf_text = None
                st.session_state.chunks = []
                st.session_state.graph_data = None
                st.session_state.vector_store = None
                st.session_state.qa_chain = None
                st.session_state.processing_complete = False
                
                # 2. 处理PDF
                result = process_pdfs([uploaded_files])
                if not result["success"]:
                    st.error(result["error"])
                    return
                
                st.session_state.pdf_text = result["text"]
                st.success(f"✅ 成功提取文本，共{result['page_count']}页")
                
                # 3. 文本分块
                with st.expander("🔍 文本分块详情"):
                    st.session_state.chunks = chunk_text(result["text"])
                    st.success(f"✅ 成功生成 {len(st.session_state.chunks)} 个文档块")
                
                # 4. 提取实体和关系
                with st.spinner("正在构建知识图谱..."):
                    st.session_state.graph_data = extract_entities_relations(st.session_state.chunks)
                    st.success(f"✅ 知识图谱构建完成，包含 {len(st.session_state.graph_data['nodes'])} 个实体和 {len(st.session_state.graph_data['edges'])} 个关系")
                
                # 5. 创建向量存储
                with st.spinner("正在创建向量存储..."):
                    try:
                        st.session_state.vector_store = create_vector_store(st.session_state.chunks)
                        st.success("✅ 向量存储创建成功")
                    except Exception as e:
                        st.error(f"❌ 创建向量存储失败: {str(e)}")
                        return
                
                # 6. 创建问答链
                with st.spinner("正在初始化问答系统..."):
                    try:
                        st.session_state.qa_chain = create_qa_chain(
                            llm_type=st.session_state.llm_type,
                            vector_store=st.session_state.vector_store,
                            graph=st.session_state.graph_data
                        )
                        st.success("✅ 问答系统初始化完成")
                    except Exception as e:
                        st.error(f"❌ 初始化问答系统失败: {str(e)}")
                        return
                
                # 处理完成
                st.session_state.processing_complete = True
                st.success("🎉 文档处理完成！您现在可以查看知识图谱或进行智能问答")
                
                # 提供页面跳转建议
                col1, col2 = st.columns(2)
                with col1:
                    if st.button("📊 查看知识图谱"):
                        st.session_state.current_page = "知识图谱"
                        st.rerun()
                with col2:
                    if st.button("💬 开始智能问答"):
                        st.session_state.current_page = "智能问答"
                        st.rerun()
    
    # 显示处理状态
    if hasattr(st.session_state, 'processing_complete') and st.session_state.processing_complete:
        st.markdown("""<div class='success-box'>
        <strong>✅ 文档已处理完成</strong><br>
        - 文本提取: 已完成<br>
        - 知识图谱: 已构建<br>
        - 向量存储: 已创建<br>
        - 问答系统: 已初始化
        </div>""", unsafe_allow_html=True)

def show_knowledge_graph_page():
    """
    知识图谱页面
    """
    st.subheader("📊 知识图谱可视化", anchor="graph-header")
    
    # 检查是否有知识图谱数据
    if not hasattr(st.session_state, 'graph_data') or st.session_state.graph_data is None:
        st.warning("⚠️ 尚未处理文档，请先上传并处理文档")
        if st.button("🔙 返回文档上传"):
            st.session_state.current_page = "文档上传"
            st.rerun()
        return
    
    # 显示知识图谱统计信息
    st.markdown(f"""<div class='info-box'>
    <strong>📊 知识图谱统计</strong><br>
    - 实体数量: {len(st.session_state.graph_data['nodes'])}<br>
    - 关系数量: {len(st.session_state.graph_data['edges'])}
    </div>""", unsafe_allow_html=True)
    
    # 可视化配置
    st.sidebar.subheader("可视化配置")
    max_nodes = st.sidebar.slider("最大显示节点数", 50, 500, 200)
    
    # 生成并显示知识图谱
    with st.spinner("正在生成知识图谱可视化..."):
        graph_html = visualize_graph(
            st.session_state.graph_data,
            max_nodes=max_nodes
        )
        st.components.v1.html(graph_html, height=600, scrolling=True)

def show_qa_page():
    """
    智能问答页面
    """
    st.subheader("💬 智能问答系统", anchor="qa-header")
    
    # 检查是否初始化了问答系统
    if not hasattr(st.session_state, 'qa_chain') or st.session_state.qa_chain is None:
        st.warning("⚠️ 尚未初始化问答系统，请先上传并处理文档")
        if st.button("🔙 返回文档上传"):
            st.session_state.current_page = "文档上传"
            st.rerun()
        return
    
    # 初始化历史记录
    if 'qa_history' not in st.session_state:
        st.session_state.qa_history = []
    
    # 使用一个临时变量来存储当前问题，避免直接修改widget的session_state
    if 'temp_question' not in st.session_state:
        st.session_state.temp_question = ""
    
    # 示例问题
    st.markdown("### 示例问题")
    col1, col2 = st.columns(2)
    example_questions = [
        "公司的主要财务指标有哪些？",
        "年度营收增长情况如何？",
        "主要业务板块有哪些？",
        "管理层对未来的展望是什么？"
    ]
    
    for i, example in enumerate(example_questions):
        with col1 if i % 2 == 0 else col2:
            if st.button(example, use_container_width=True, key=f"example_{i}"):
                # 使用临时变量存储选中的示例问题
                st.session_state.temp_question = example
                # 重新运行页面以更新输入框
                st.rerun()
    
    # 用户提问区域 - 使用临时变量作为默认值
    user_question = st.text_input(
        "请输入您的问题",
        value=st.session_state.temp_question,
        placeholder="例如：公司的净利润是多少？",
        key="user_question_input"
    )
    
    # 如果用户手动修改了输入框，更新临时变量
    if user_question != st.session_state.temp_question:
        st.session_state.temp_question = user_question
    
    # 提交按钮
    col1, col2 = st.columns([1, 8])
    with col1:
        submit_button = st.button("🚀 发送", type="primary", use_container_width=True)
    with col2:
        if st.button("🗑️ 清空问题", use_container_width=True):
            st.session_state.temp_question = ""
            st.rerun()
    
    # 回答问题
    if submit_button and user_question:
        with st.spinner("正在生成答案..."):
            try:
                # 调用问答链获取答案
                answer = st.session_state.qa_chain.run(user_question)
                
                # 保存到历史记录
                st.session_state.qa_history.append({
                    "question": user_question,
                    "response": answer
                })
                
                # 显示答案
                st.markdown("### 📝 回答")
                st.markdown(f"""<div class='success-box'>
                {answer}
                </div>""", unsafe_allow_html=True)
                
                # 清空临时问题
                st.session_state.temp_question = ""
                # 重新运行页面以更新UI
                st.rerun()
            except Exception as e:
                st.error(f"❌ 生成答案时出错: {str(e)}")
    
    # 显示历史对话
    if st.session_state.qa_history:
        st.markdown("### 📚 历史对话")
        for i, item in enumerate(st.session_state.qa_history[::-1]):
            with st.expander(f"💬 问题 {len(st.session_state.qa_history) - i}"):
                st.markdown(f"**Q:** {item['question']}")
                st.markdown(f"**A:** {item['response']}")
    
    # 清空历史记录
    if st.session_state.qa_history:
        if st.button("🗑️ 清空历史记录", type="secondary"):
            st.session_state.qa_history = []
            st.rerun()
    
    # 显示处理状态
    if hasattr(st.session_state, 'chunks') and st.session_state.chunks:
        st.markdown("### 📊 处理状态")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("处理的文本块", len(st.session_state.chunks))
        with col2:
            if hasattr(st.session_state, 'graph_data') and st.session_state.graph_data:
                st.metric("知识图谱实体", len(st.session_state.graph_data['nodes']))
            else:
                st.metric("知识图谱实体", "未生成")
        with col3:
            if hasattr(st.session_state, 'vector_store') and st.session_state.vector_store:
                st.metric("向量存储状态", "已创建")
            else:
                st.metric("向量存储状态", "未创建")

# 程序入口
if __name__ == "__main__":
    main()