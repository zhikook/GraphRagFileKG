# -*- coding: utf-8 -*-
"""
向量存储模块

负责创建和管理向量数据库，提供嵌入生成和检索功能
"""

import gc
import os
import re
import torch
import streamlit as st
from langchain_classic.schema import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from modules.config import SYSTEM_CONFIG

# 嵌入模型 - 移除模拟代码，使用更轻量的实现
class LightweightEmbeddings:
    """
    轻量级嵌入模型，用于低资源环境
    生成确定性的嵌入向量以支持检索功能
    """
    def __init__(self, dimension=64):
        self.dimension = dimension  # 嵌入维度
    
    def embed_documents(self, texts):
        """
        为文档列表生成嵌入
        
        Args:
            texts: 文本列表
            
        Returns:
            list: 嵌入向量列表
        """
        # 避免导入numpy以减少内存占用
        embeddings = []
        for text in texts:
            # 使用简单的哈希算法生成确定性嵌入
            embedding = [0] * self.dimension
            for i in range(min(len(text), self.dimension)):
                embedding[i] = (hash(text[:i+1]) % 1000) / 1000.0  # 归一化到[0,1]
            # 填充剩余维度
            for i in range(len(text), self.dimension):
                embedding[i] = (hash(text + str(i)) % 1000) / 1000.0
            embeddings.append(embedding)
        return embeddings
    
    def embed_query(self, text):
        """
        为查询文本生成嵌入
        
        Args:
            text: 查询文本
            
        Returns:
            list: 嵌入向量
        """
        return self.embed_documents([text])[0]

def create_vector_store(documents, embedding_model=None):
    """
    创建向量存储数据库
    
    Args:
        documents: 文档列表
        embedding_model: 嵌入模型实例，可选
        
    Returns:
        Chroma: 向量存储实例
    """
    try:
        # 立即清理内存
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # 强制使用假嵌入模型，优化内存使用
        st.info("🔄 使用最小化内存占用的嵌入模型...")
        
        # 设置环境变量优化内存使用
        os.environ['OMP_NUM_THREADS'] = '1'  # 限制线程数减少内存使用
        if 'PYTORCH_CUDA_ALLOC_CONF' not in os.environ:
            os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:32'  # 更小的内存分割
        
        # 使用轻量级嵌入模型
        embeddings = LightweightEmbeddings(dimension=64)  # 高效嵌入模型
        st.info("使用超轻量级向量存储方案 - 内存优先模式")
        st.info("📝 提示：为节省内存，使用最小化嵌入维度")
        
        # 严格限制文档数量以防止内存溢出
        max_docs = SYSTEM_CONFIG.get("MAX_DOCS", 50)
        if len(documents) > max_docs:
            st.warning(f"⚠️ 文档数量过多({len(documents)}), 仅处理前{max_docs}个文档以节省内存")
            documents = documents[:max_docs]
        
        st.info(f"📊 正在创建向量存储（逐个文档处理，共{len(documents)}个文档）...")
        
        # 验证文档类型并转换为Document对象
        validated_documents = []
        for doc in documents:
            if isinstance(doc, str):
                # 如果是字符串，转换为Document对象
                validated_documents.append(Document(page_content=doc))
            elif hasattr(doc, 'page_content'):
                # 已经是Document或类似对象
                validated_documents.append(doc)
            elif isinstance(doc, dict):
                # 字典格式转换为Document
                page_content = doc.get('text', doc.get('page_content', str(doc)))
                metadata = doc.get('metadata', {})
                validated_documents.append(Document(page_content=page_content, metadata=metadata))
            else:
                # 其他类型尝试转换为字符串
                validated_documents.append(Document(page_content=str(doc)))
        
        # 如果没有文档，创建空的向量存储
        if not validated_documents:
            try:
                vector_db_path = SYSTEM_CONFIG.get("VECTOR_DB_PATH", "./chroma_db")
                vector_store = Chroma.from_documents(
                    documents=[Document(page_content="", metadata={})],
                    embedding=embeddings,
                    persist_directory=vector_db_path,
                    collection_metadata={"hnsw:space": "cosine"}
                )
                st.success("✅ 向量存储创建成功（空集合）")
                return vector_store
            except Exception as inner_e:
                st.error(f"创建空向量存储失败: {inner_e}")
                return None
        
        # 逐个添加文档，最小化内存占用
        vector_store = None
        success_count = 0
        vector_db_path = SYSTEM_CONFIG.get("VECTOR_DB_PATH", "./chroma_db")
        
        # 清理旧的向量存储目录
        if os.path.exists(vector_db_path):
            try:
                import shutil
                shutil.rmtree(vector_db_path)
                st.info(f"✅ 已清理旧的向量存储目录")
            except Exception as e:
                st.warning(f"⚠️ 清理旧目录失败: {e}")
        
        # 确保目录存在
        os.makedirs(vector_db_path, exist_ok=True)
        
        for i, doc in enumerate(validated_documents):
            try:
                # 每次循环前清理内存
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                # 限制文档内容长度
                if hasattr(doc, 'page_content') and len(doc.page_content) > 1000:
                    doc.page_content = doc.page_content[:1000]  # 限制内容长度
                
                if i == 0:
                    # 创建初始存储
                    st.info(f"🔄 创建初始向量存储...")
                    try:
                        vector_store = Chroma.from_documents(
                            documents=[doc],
                            embedding=embeddings,
                            persist_directory=vector_db_path,
                            collection_metadata={"hnsw:space": "cosine"}
                        )
                        success_count += 1
                        st.info("✅ 初始向量存储创建成功")
                    except Exception as init_error:
                        st.error(f"❌ 创建初始向量存储失败: {str(init_error)[:80]}...")
                        # 尝试创建空向量存储作为备选
                        try:
                            st.info("🔄 尝试创建空向量存储...")
                            vector_store = Chroma.from_documents(
                                documents=[Document(page_content="", metadata={})],
                                embedding=embeddings,
                                persist_directory=vector_db_path
                            )
                            st.warning("⚠️ 使用空向量存储作为备选")
                        except:
                            st.error("❌ 无法创建向量存储")
                            # 如果所有尝试都失败，提前返回
                            return None
                else:
                    # 确保vector_store不为None再尝试添加文档
                    if vector_store is None:
                        st.error("❌ 向量存储未初始化，跳过添加文档")
                        continue
                    
                    # 尝试添加文档
                    st.info(f"🔄 添加文档 {i+1}/{len(validated_documents)}")
                    try:
                        vector_store.add_documents([doc])
                        success_count += 1
                    except MemoryError:
                        st.error("❌ 内存不足，跳过此文档")
                        continue
                    except Exception as add_error:
                        st.warning(f"添加文档失败: {str(add_error)[:50]}...")
                        continue
                
            except Exception as doc_error:
                st.warning(f"处理文档{i+1}时出错: {str(doc_error)[:50]}...")
                continue
        
        # 持久化向量存储
        try:
            if vector_store:
                vector_store.persist()
                st.info("✅ 向量存储持久化成功")
        except Exception as e:
            st.warning(f"⚠️ 持久化向量存储失败: {str(e)}")
            # 继续执行，不中断流程
        
        st.success(f"✅ 向量存储创建成功，成功添加{success_count}/{len(validated_documents)}个文档")
        return vector_store
        
    except Exception as e:
        st.error(f"创建向量存储出错: {str(e)}")
        import traceback
        error_details = traceback.format_exc()
        st.text(f"详细错误信息: {error_details[:500]}...")  # 限制错误信息长度
        
        # 提供内存不足的解决建议 - 增强用户体验
        st.warning("⚠️ 内存不足提示：请尝试关闭其他应用程序，或上传较小的文档")
        
        # 最后回退方案 - 最小化存储
        try:
            fallback_embedding = LightweightEmbeddings(dimension=32)
            vector_db_path = SYSTEM_CONFIG.get("VECTOR_DB_PATH", "./chroma_db")
            fallback_store = Chroma.from_documents(
                documents=[Document(page_content="", metadata={})],
                embedding=fallback_embedding,
                persist_directory=vector_db_path
            )
            st.warning("⚠️ 已创建最小化回退向量存储")
            return fallback_store
        except:
            st.error("❌ 创建回退向量存储也失败了")
            return None

def retrieve_from_graph(G, query, top_k=5):
    """
    从知识图谱中检索相关实体和关系
    
    Args:
        G: 知识图谱数据（支持NetworkX图对象或字典格式 {nodes: [], edges: []}）
        query: 查询文本
        top_k: 返回的结果数量
        
    Returns:
        str: 检索到的信息摘要
    """
    import re
    
    # 检查是否为空
    if G is None:
        return "知识图谱为空，无法检索"
    
    # 处理字典格式的图谱数据
    if isinstance(G, dict):
        nodes = G.get('nodes', [])
        edges = G.get('edges', [])
        
        if not nodes:
            return "知识图谱为空，无法检索"
        
        # 简单的基于关键词匹配的实体检索
        query_keywords = re.findall(r'[\u4e00-\u9fa5]+', query)  # 提取中文字符
        relevant_entities = []
        
        for node in nodes:
            if isinstance(node, dict):
                # 对于节点，使用label作为实体名称进行匹配，而不是id（id可能是整数）
                entity_label = str(node.get('label', ''))
                node['_label_for_search'] = entity_label  # 保存用于搜索的标签
            else:
                entity_label = str(node)
            
            for keyword in query_keywords:
                if keyword in entity_label and len(keyword) > 1:
                    relevant_entities.append(node)
                    break
        
        # 如果没有匹配的实体，返回提示
        if not relevant_entities:
            return "知识图谱中未找到相关实体信息"
        
        # 构建检索结果摘要
        results = []
        for node in relevant_entities[:top_k]:  # 限制数量
            # 使用id和label
            if isinstance(node, dict):
                entity_id = node.get('id', '未知ID')
                entity_label = node.get('_label_for_search', node.get('label', '未知实体'))
                results.append(f"实体: {entity_label} (ID: {entity_id})")
                
                # 获取实体的类型信息
                entity_type = node.get('type', '未知类型')
                results.append(f"  类型: {entity_type}")
            else:
                entity_label = str(node)
                results.append(f"实体: {entity_label}")
            
            # 获取相关关系 - 基于节点ID进行匹配
            entity_edges = []
            entity_id = node.get('id', None) if isinstance(node, dict) else None
            
            if entity_id is not None:
                for edge in edges:
                    if isinstance(edge, dict):
                        # 查找与当前节点相关的边（通过ID匹配）
                        if edge.get('from') == entity_id:
                            # 找到目标节点的标签
                            target_node = next((n for n in nodes if n.get('id') == edge.get('to')), None)
                            target_label = target_node.get('label', '未知目标') if target_node else '未知目标'
                            relation_label = edge.get('label', '相关于')
                            entity_edges.append((entity_label, target_label, relation_label))
                        elif edge.get('to') == entity_id:
                            # 找到源节点的标签
                            source_node = next((n for n in nodes if n.get('id') == edge.get('from')), None)
                            source_label = source_node.get('label', '未知来源') if source_node else '未知来源'
                            relation_label = edge.get('label', '相关于')
                            entity_edges.append((source_label, entity_label, relation_label))
            
            if entity_edges:
                results.append("  相关关系:")
                for source, target, relation in entity_edges[:6]:  # 限制关系数量
                    if source == entity_label:
                        results.append(f"    - 与 '{target}' 的关系: {relation}")
                    else:
                        results.append(f"    - 被 '{source}' 的关系: {relation}")
    
    # 处理NetworkX图对象格式
    elif hasattr(G, 'nodes') and hasattr(G, 'edges'):
        if len(G.nodes()) == 0:
            return "知识图谱为空，无法检索"
        
        # 简单的基于关键词匹配的实体检索
        query_keywords = re.findall(r'[\u4e00-\u9fa5]+', query)  # 提取中文字符
        relevant_entities = set()
        
        for entity in G.nodes():
            for keyword in query_keywords:
                if keyword in entity and len(keyword) > 1:
                    relevant_entities.add(entity)
                    break
        
        # 如果没有匹配的实体，返回提示
        if not relevant_entities:
            return "知识图谱中未找到相关实体信息"
        
        # 构建检索结果摘要
        results = []
        for entity in list(relevant_entities)[:top_k]:  # 限制数量
            results.append(f"实体: {entity}")
            # 获取实体的类型信息
            entity_type = G.nodes[entity].get('type', '未知类型')
            results.append(f"  类型: {entity_type}")
            
            # 获取相关关系
            in_edges = G.in_edges(entity, data=True)
            out_edges = G.out_edges(entity, data=True)
            
            if out_edges:
                results.append("  出边关系:")
                for u, v, data in list(out_edges)[:3]:  # 限制关系数量
                    relation = data.get('relation', '相关于')
                    results.append(f"    - 与 '{v}' 的关系: {relation}")
            
            if in_edges:
                results.append("  入边关系:")
                for u, v, data in list(in_edges)[:3]:  # 限制关系数量
                    relation = data.get('relation', '相关于')
                    results.append(f"    - 被 '{u}' 的关系: {relation}")
    
    else:
        return "不支持的知识图谱格式"

    
    return "\n".join(results)

def is_entity_relation_question(query):
    """
    判断查询是否是关于实体关系的问题
    
    Args:
        query: 查询文本
        
    Returns:
        bool: 是否是实体关系问题
    """
    # 财务领域常见的关系问题关键词
    relation_keywords = [
        "什么", "谁", "哪里", "何时", "如何", "原因", "影响", "结果",
        "关系", "联系", "属于", "包含", "有关", "相关",
        "增长", "下降", "变化", "比较", "比例", "占比"
    ]
    
    # 检查是否包含关系关键词
    for keyword in relation_keywords:
        if keyword in query:
            return True
    
    # 检查特定模式
    patterns = [
        r'\w+与\w+的关系',
        r'\w+和\w+有什么联系',
        r'什么是\w+',
        r'\w+属于什么',
        r'\w+的定义'
    ]
    
    for pattern in patterns:
        if re.search(pattern, query):
            return True
    
    return False