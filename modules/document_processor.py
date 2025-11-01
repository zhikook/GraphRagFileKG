# -*- coding: utf-8 -*-
"""
文档处理模块

负责PDF文档的上传、加载和文本分块处理
"""

import os
import gc
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from modules.config import SYSTEM_CONFIG

# 文本切割

def chunk_text(text):
    """
    将文本切分为多个块
    
    Args:
        text: 要切分的文本
    
    Returns:
        list: 文本块列表
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=SYSTEM_CONFIG["CHUNK_SIZE"],
        chunk_overlap=SYSTEM_CONFIG["CHUNK_OVERLAP"],
        separators=["\n\n", "\n", "。", ".", " ", ""]
    )
    
    chunks = text_splitter.split_text(text)
    
    # 限制总块数
    max_chunks = SYSTEM_CONFIG["MAX_CHUNKS"]
    if len(chunks) > max_chunks:
        chunks = chunks[:max_chunks]
        st.warning(f"⚠️ 文本分块数量过多，仅保留前{max_chunks}个块")
    
    return chunks

def process_pdfs(uploaded_files):
    """
    处理上传的多个PDF文件，提取文本并进行优化的分块
    
    Args:
        uploaded_files: Streamlit上传的文件对象列表
    
    Returns:
        list: 处理后的文档分块列表
    """
    documents = []
    # 确保上传目录存在 - 数据持久化准备
    upload_dir = os.path.join("data", "uploads")
    if not os.path.exists(upload_dir):
        os.makedirs(upload_dir)
    
    # 限制处理的文件数量
    max_files = SYSTEM_CONFIG["MAX_FILES"]
    limited_files = uploaded_files[:max_files]
    
    if len(uploaded_files) > max_files:
        st.warning(f"⚠️ 文件数量过多，仅处理前{max_files}个文件")
    
    # 逐个处理上传的PDF文件
    for file_idx, file in enumerate(limited_files):
        # 检查文件大小
        max_file_size_mb = SYSTEM_CONFIG["MAX_FILE_SIZE_MB"]
        if file.size > max_file_size_mb * 1024 * 1024:
            st.warning(f"⚠️ 文件 {file.name} 超过{max_file_size_mb}MB，可能会导致性能问题")
        
        try:
            # 保存上传的文件到uploads目录 - 保留原始文件
            file_path = os.path.join(upload_dir, file.name)
            with open(file_path, "wb") as f:
                f.write(file.getbuffer())
            
            # 使用PyPDFLoader加载PDF - 专业PDF处理组件
            st.info(f"📄 正在加载文件: {file.name}")
            loader = PyPDFLoader(file_path)
            
            # 限制加载的页数
            max_pages = SYSTEM_CONFIG["MAX_PAGES"]
            pages = []
            for i, page in enumerate(loader.lazy_load()):  # 使用lazy_load逐步加载
                pages.append(page)
                if i >= max_pages - 1:
                    st.warning(f"⚠️ 文件 {file.name} 页数超过{max_pages}，仅处理前{max_pages}页")
                    break
                
                # 进度反馈
                if (i + 1) % 10 == 0:
                    st.info(f"📄 已加载 {i + 1} 页")
            
            documents.extend(pages)  # 合并所有文档页面
            
            # 实时反馈处理进度
            st.success(f"✅ 已处理文件: {file.name} ({len(pages)}页)")
            
            # 定期执行垃圾回收
            gc.collect()
        except Exception as e:
            st.error(f"❌ 处理文件 {file.name} 时出错: {str(e)}")
            # 继续处理其他文件
            continue
    
    if not documents:
        st.error("❌ 没有成功加载任何文档")
        return {
            "success": False,
            "error": "没有成功加载任何文档",
            "text": "",
            "page_count": 0,
            "chunks": []
        }
    
    st.info(f"📊 总共加载了 {len(documents)} 页文档")
    
    # 针对上市公司报告优化的文本分块策略 - 确保财务信息完整性
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=SYSTEM_CONFIG["CHUNK_SIZE"],  # 减小块大小以降低内存使用
        chunk_overlap=SYSTEM_CONFIG["CHUNK_OVERLAP"],  # 适当的重叠以保持上下文
        separators=["\n\n", "\n", "。", ".", " ", ""]  # 多语言分隔符支持
    )
    
    # 分批处理文档以优化内存使用
    batch_size = 20
    chunks = []
    
    for i in range(0, len(documents), batch_size):
        batch = documents[i:i + batch_size]
        batch_chunks = text_splitter.split_documents(batch)
        chunks.extend(batch_chunks)
        st.info(f"🔄 已处理 {min(i + batch_size, len(documents))}/{len(documents)} 页")
        
        # 定期执行垃圾回收
        gc.collect()
    
    # 限制总块数
    max_chunks = SYSTEM_CONFIG["MAX_CHUNKS"]
    if len(chunks) > max_chunks:
        chunks = chunks[:max_chunks]
        st.warning(f"⚠️ 文档分块数量过多，仅保留前{max_chunks}个块")
    
    st.success(f"✅ 成功生成 {len(chunks)} 个文档块")
    # 合并所有文本用于返回
    full_text = "\n".join([chunk.page_content for chunk in chunks])
    return {
        "success": True,
        "text": full_text,
        "page_count": len(documents),
        "chunks": chunks
    }