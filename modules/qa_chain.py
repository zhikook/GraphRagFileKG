# -*- coding: utf-8 -*-
"""
问答链模块

负责构建多模态问答链，整合向量检索和知识图谱
"""

import streamlit as st
from langchain_classic.chains.llm import LLMChain
from langchain_classic.prompts import PromptTemplate
from modules.config import SYSTEM_CONFIG
from modules.vector_store import retrieve_from_graph, is_entity_relation_question

# 多源问答链类
class MultiSourceQAChain:
    """
    多源问答链，整合向量检索和知识图谱的信息
    """
    def __init__(self, llm, vector_store=None, graph=None):
        """
        初始化多源问答链
        
        Args:
            llm: 语言模型
            vector_store: 向量存储实例
            graph: 知识图谱实例
        """
        self.llm = llm
        self.vector_store = vector_store
        self.graph = graph
        
        # 创建检索提示模板
        self.retrieval_prompt = PromptTemplate(
            input_variables=["context", "question"],
            template="""基于以下上下文信息回答用户问题。

上下文:
{context}

问题:
{question}

请以自然、友好的语言回答问题。如果上下文中没有足够信息，请说"根据提供的信息无法回答该问题"。
回答:"""
        )
        
        # 创建多源检索提示模板
        self.multi_source_prompt = PromptTemplate(
            input_variables=["vector_context", "graph_context", "question"],
            template="""请基于以下来自文档检索和知识图谱的信息，综合回答用户问题。

文档检索信息:
{vector_context}

知识图谱信息:
{graph_context}

问题:
{question}

请综合两种信息来源，以自然、友好的语言回答问题。如果信息不足，请说"根据提供的信息无法回答该问题"。
回答:"""
        )
        
        # 创建QA链
        self.retrieval_chain = LLMChain(
            llm=llm,
            prompt=self.retrieval_prompt
        )
        
        self.multi_source_chain = LLMChain(
            llm=llm,
            prompt=self.multi_source_prompt
        )
    
    def _retrieve_from_vector_store(self, query, k=3):
        """
        从向量存储中检索相关文档
        
        Args:
            query: 查询文本
            k: 返回的文档数量
            
        Returns:
            str: 检索到的文档内容
        """
        if self.vector_store is None:
            return "向量存储不可用"
        
        try:
            # 检索相关文档
            results = self.vector_store.similarity_search(query, k=k)
            context = "\n\n".join([doc.page_content for doc in results])
            return context
        except Exception as e:
            st.warning(f"向量检索出错: {e}")
            return "向量检索失败"
    
    def _retrieve_from_graph(self, query, k=3):
        """
        从知识图谱中检索相关信息
        
        Args:
            query: 查询文本
            k: 返回的结果数量
            
        Returns:
            str: 检索到的图谱信息
        """
        if self.graph is None:
            return "知识图谱不可用"
        
        try:
            context = retrieve_from_graph(self.graph, query, top_k=k)
            return context
        except Exception as e:
            st.warning(f"图谱检索出错: {e}")
            return "图谱检索失败"
    
    def run(self, query):
        """
        运行问答链回答问题
        
        Args:
            query: 用户问题
            
        Returns:
            str: 回答内容
        """
        # 判断是否是实体关系问题
        is_relation_question = is_entity_relation_question(query)
        
        # 策略选择
        if is_relation_question and self.graph is not None:
            # 实体关系问题优先使用图谱和向量的结合
            vector_context = self._retrieve_from_vector_store(query)
            graph_context = self._retrieve_from_graph(query)
            
            # 多源检索
            try:
                response = self.multi_source_chain.run(
                    vector_context=vector_context,
                    graph_context=graph_context,
                    question=query
                )
                return response
            except Exception as e:
                st.error(f"多源检索失败: {e}")
                # 回退到仅向量检索
                try:
                    response = self.retrieval_chain.run(
                        context=vector_context,
                        question=query
                    )
                    return response
                except Exception as fallback_error:
                    st.error(f"回退检索也失败: {fallback_error}")
                    return "无法处理您的问题，请稍后再试"
        else:
            # 常规问题使用向量检索
            vector_context = self._retrieve_from_vector_store(query)
            try:
                response = self.retrieval_chain.run(
                    context=vector_context,
                    question=query
                )
                return response
            except Exception as e:
                st.error(f"向量检索失败: {e}")
                # 尝试使用图谱作为回退
                if self.graph is not None:
                    graph_context = self._retrieve_from_graph(query)
                    try:
                        response = self.retrieval_chain.run(
                            context=graph_context,
                            question=query
                        )
                        return response
                    except Exception as fallback_error:
                        st.error(f"图谱回退也失败: {fallback_error}")
                return "无法处理您的问题，请稍后再试"

def create_qa_chain(llm_type="阿里百炼", vector_store=None, graph=None):
    """
    创建问答链
    
    Args:
        llm_type: 语言模型类型，当前仅支持: "阿里百炼"
        vector_store: 向量存储实例
        graph: 知识图谱实例
        
    Returns:
        MultiSourceQAChain: 多源问答链实例
    """
    try:
        # 直接检查是否为阿里百炼类型
        if llm_type == "阿里百炼":
            try:
                from langchain_openai import ChatOpenAI
                from modules.config import load_ali_bailian_config
                
                st.info("🔄 尝试加载阿里百炼模型...")
                # 加载阿里百炼配置
                bailian_config = load_ali_bailian_config()
                if bailian_config:
                    # 创建阿里百炼LLM实例
                    llm = ChatOpenAI(
                        temperature=0.7,
                        api_key=bailian_config['access_key'],
                        base_url=bailian_config['base_url'],
                        model=bailian_config['model']
                    )
                    st.success("✅ 成功加载阿里百炼模型")
                else:
                    st.error("❌ 未找到阿里百炼配置，请先配置API凭证")
                    llm = MockLLM()
            except Exception as e:
                st.error(f"❌ 加载阿里百炼模型失败: {e}")
                # 回退到模拟LLM
                llm = MockLLM()
        else:
            # 默认使用阿里百炼
            st.info("ℹ️ 默认使用阿里百炼模型")
            try:
                from langchain_openai import ChatOpenAI
                from modules.config import load_ali_bailian_config
                
                # 加载阿里百炼配置
                bailian_config = load_ali_bailian_config()
                if bailian_config:
                    # 创建阿里百炼LLM实例
                    llm = ChatOpenAI(
                        temperature=0.7,
                        api_key=bailian_config['access_key'],
                        base_url=bailian_config['base_url'],
                        model=bailian_config['model']
                    )
                    st.success("✅ 成功加载阿里百炼模型")
                else:
                    st.error("❌ 未找到阿里百炼配置，请先配置API凭证")
                    # 返回最小化的回退问答链
                    return MinimalQAChain()
            except Exception as e:
                st.error(f"❌ 加载阿里百炼模型失败: {e}")
                # 返回最小化的回退问答链
                return MinimalQAChain()
        
        # 创建多源问答链
        qa_chain = MultiSourceQAChain(
            llm=llm,
            vector_store=vector_store,
            graph=graph
        )
        
        st.success("✅ 成功创建问答链")
        return qa_chain
    except Exception as e:
        st.error(f"❌ 创建问答链失败: {e}")
        # 返回最小化的回退问答链
        return MinimalQAChain()

# MockLLM类已被移除，现在仅支持阿里百炼模型

# 最小化回退问答链
class MinimalQAChain:
    """
    最小化的回退问答链
    """
    def run(self, query):
        return "系统目前无法处理问答请求。请确保已正确配置语言模型。"