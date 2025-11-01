import re
import jieba
import jieba.posseg as pseg
import json
import gc
from collections import defaultdict, Counter
from pyvis.network import Network
import warnings
warnings.filterwarnings('ignore')

# 全局变量
stop_words = set()
entity_counter = Counter()
relation_counter = Counter()

# 初始化停用词
def init_stop_words():
    global stop_words
    # 中文停用词
    stop_words.update(['的', '了', '和', '与', '或', '在', '是', '有', '为', '被', '将', '这', '那', '等', '对', '对于', '关于', '按照', '通过', '由于', '因此', '所以', '因为'])
    # 财务领域常见词（不设为停用词，因为可能是重要实体）
    # 我们将在实体过滤阶段处理这些词
    print("停用词初始化完成")

# 实体类型映射
entity_type_mapping = {
    'ORG': '组织',
    'PERSON': '人物',
    'LOCATION': '地点',
    'DATE': '日期',
    'MONEY': '金额',
    'PERCENT': '百分比',
    'NUMBER': '数字',
    'PRODUCT': '产品',
    'EVENT': '事件',
    '财务指标': '财务指标',
    '业务领域': '业务领域',
    '公司': '公司',
    '人物': '人物',
    '关键词': '关键词',
    '规则实体': '规则实体'
}

# 财务领域实体模式
financial_entity_patterns = {
    '财务指标': [r'[利润|收入|成本|费用|资产|负债|权益|现金流][总额|净额|率|额]?', r'RO[AE]?', r'毛利率', r'净利率', r'资产负债率', r'流动比率', r'速动比率'],
    '业务领域': [r'[^\s]+业务', r'[^\s]+板块', r'[^\s]+领域', r'[^\s]+市场'],
    '公司': [r'[\u4e00-\u9fa5a-zA-Z0-9]+[公司|集团|企业|有限|股份|责任]+', r'[A-Z]{2,}', r'[0-9A-Z]{3,}-[0-9A-Z]{1,}'],
    '人物': [r'[^\s]+[先生|女士]', r'[^\s]+[总|经理|总监|董事]']
}

# 关系模式词典
relation_patterns = {
    '关联': [r'(关联|相关|有关)', r'(与|和|同)[^，。；；！？]{0,10}(合作|关联)'],
    '投资': [r'(投资|入股|持股|收购|并购|注资)', r'向[^，。；；！？]{0,10}(投资|注资)'],
    '合作': [r'(合作|联合|共同|协作)', r'(与|和|同)[^，。；；！？]{0,10}(合作|联合)'],
    '提供': [r'(提供|供应|给予|交付)', r'为[^，。；；！？]{0,10}(提供|供应)'],
    '拥有': [r'(拥有|持有|控制|掌握)', r'[^\s]+[的所有权|的股份]'],
    '属于': [r'(属于|归属于|隶属于)', r'是[^，。；；！？]{0,10}的'],
    '产生': [r'(产生|带来|导致|造成)', r'由[^，。；；！？]{0,10}(引起|导致)'],
    '影响': [r'(影响|作用于|改变|决定)', r'对[^，。；；！？]{0,10}(有|产生|造成)[^，。；；！？]{0,10}(影响|作用)']
}

# 文本预处理
def preprocess_text(text):
    """文本预处理，分割句子"""
    # 移除多余空白字符
    text = re.sub(r'\s+', ' ', text)
    # 使用正则表达式分割句子
    sentences = re.split(r'[。；！？]', text)
    # 过滤空句子
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences

# 提取实体
def extract_entities(text):
    """提取实体"""
    global entity_counter
    entities = []
    
    # 重置计数器
    entity_counter = Counter()
    
    # 分割文本为句子
    sentences = preprocess_text(text)
    
    # 1. 使用jieba分词提取潜在实体
    all_words = []
    for sentence in sentences:
        words = pseg.cut(sentence)
        # 收集名词和动词作为潜在实体
        for word, flag in words:
            if flag.startswith('n') or flag.startswith('v') or flag.startswith('j'):
                all_words.append(word)
    
    # 统计词频
    word_counts = Counter(all_words)
    
    # 提取高频词作为实体
    for word, count in word_counts.items():
        # 过滤太短的词和停用词
        if len(word) > 1 and word not in stop_words and not word.isdigit():
            entities.append((word, '规则实体', count / len(all_words)))
    
    # 2. 使用模式匹配提取财务领域实体
    for entity_type, patterns in financial_entity_patterns.items():
        for pattern in patterns:
            matches = re.findall(pattern, text)
            for match in matches:
                # 确保匹配结果是字符串
                if isinstance(match, tuple):
                    match_text = match[0] if match else ''
                else:
                    match_text = match
                
                if match_text and len(match_text) > 1 and not match_text.isdigit():
                    # 提高财务领域实体的分数
                    entities.append((match_text, entity_type, 0.8))
    
    # 3. 合并重复实体，保留最高分数
    entity_dict = {}
    for entity, entity_type, score in entities:
        if entity not in entity_dict or score > entity_dict[entity][1]:
            entity_dict[entity] = (entity_type, score)
        entity_counter[entity] += 1
    
    # 转换为列表并排序
    result = [(entity, entity_type, score) for entity, (entity_type, score) in entity_dict.items()]
    result.sort(key=lambda x: x[2], reverse=True)
    
    # 限制实体数量，避免过多低质量实体
    result = result[:100]
    
    print(f"提取到 {len(result)} 个实体")
    return result

# 提取关系
def extract_relations(text, entities):
    """提取关系"""
    global relation_counter
    relations = []
    
    # 重置计数器
    relation_counter = Counter()
    
    entity_list = [e[0] for e in entities]
    
    # 分割文本为句子
    sentences = preprocess_text(text)
    
    # 为每个句子提取关系
    for sentence in sentences:
        # 找出句子中的所有实体
        sentence_entities = []
        for entity in entity_list:
            if entity in sentence and len(entity) > 1:
                # 找到实体在句子中的所有位置
                positions = []
                pos = sentence.find(entity)
                while pos != -1:
                    positions.append((entity, pos))
                    pos = sentence.find(entity, pos + 1)
                sentence_entities.extend(positions)
        
        # 按位置排序
        sentence_entities.sort(key=lambda x: x[1])
        
        # 提取实体对之间的关系
        for i in range(len(sentence_entities)):
            for j in range(i + 1, len(sentence_entities)):
                entity1, pos1 = sentence_entities[i]
                entity2, pos2 = sentence_entities[j]
                
                # 确保两个实体不是同一个
                if entity1 == entity2:
                    continue
                
                # 限制实体之间的距离，避免太远的实体产生关系
                if abs(pos1 - pos2) > 200:  # 字符距离
                    continue
                
                # 提取两个实体之间的文本
                start_pos = min(pos1, pos2)
                end_pos = max(pos1 + len(entity1), pos2 + len(entity2))
                relation_context = sentence[start_pos:end_pos]
                
                # 查找关系模式
                relation_type = "相关"
                confidence = 0.2  # 基础置信度设置较低，提高召回率
                
                # 匹配关系模式
                for rel_type, patterns in relation_patterns.items():
                    for pattern in patterns:
                        if re.search(pattern, relation_context):
                            # 匹配到模式，提高置信度
                            confidence = 0.6
                            relation_type = rel_type
                            break
                    if confidence > 0.2:
                        break
                
                # 基于实体距离调整置信度
                distance = abs(pos1 - pos2)
                distance_factor = max(0, 1 - distance / 200)  # 距离越近，因子越大
                
                # 基于实体重要性调整置信度
                entity1_count = entity_counter.get(entity1, 1)
                entity2_count = entity_counter.get(entity2, 1)
                importance_factor = min(1.0, (entity1_count + entity2_count) / 10)  # 出现次数越多越重要
                
                # 最终置信度计算
                final_confidence = confidence * 0.6 + distance_factor * 0.3 + importance_factor * 0.1
                
                # 确保置信度在合理范围内
                final_confidence = max(0.1, min(1.0, final_confidence))
                
                # 记录关系
                relations.append((entity1, entity2, relation_type, final_confidence))
                relation_counter[(entity1, entity2, relation_type)] += 1
    
    # 合并重复的关系并计算平均置信度
    relation_dict = defaultdict(list)
    for entity1, entity2, rel_type, confidence in relations:
        key = (entity1, entity2, rel_type)
        relation_dict[key].append(confidence)
    
    # 计算平均置信度
    final_relations = []
    for (entity1, entity2, rel_type), confidences in relation_dict.items():
        avg_confidence = sum(confidences) / len(confidences)
        final_relations.append((entity1, entity2, rel_type, avg_confidence))
    
    # 按置信度排序
    final_relations.sort(key=lambda x: x[3], reverse=True)
    
    print(f"提取到 {len(final_relations)} 个关系")
    return final_relations

# 构建知识图谱
def build_knowledge_graph(text):
    """构建知识图谱"""
    # 提取实体
    entities = extract_entities(text)
    
    # 如果没有实体，直接返回空结果
    if not entities:
        print("未提取到实体")
        return [], [], []
    
    # 提取关系
    relations = extract_relations(text, entities)
    
    # 过滤低置信度关系 - 使用极低的阈值以提高召回率
    threshold = 0.1  # 非常低的阈值，几乎不过滤
    filtered_relations = []
    
    for rel in relations:
        if rel[3] >= threshold:
            filtered_relations.append(rel)
    
    # 确保至少有一些关系
    if not filtered_relations and relations:
        filtered_relations = relations[:10]  # 取前10个关系
    
    # 构建节点和边
    nodes = []
    node_ids = {}
    edges = []
    
    # 添加节点
    for idx, (entity, entity_type, score) in enumerate(entities):
        # 过滤掉太短的实体和纯数字
        if len(entity) < 2 or entity.isdigit():
            continue
        
        node_ids[entity] = idx
        nodes.append({
            'id': idx,
            'label': entity,
            'type': entity_type_mapping.get(entity_type, entity_type),
            'value': min(10, entity_counter.get(entity, 1)),
            'title': f"类型: {entity_type_mapping.get(entity_type, entity_type)}\n重要性: {entity_counter.get(entity, 1)}\n得分: {score:.2f}"
        })
    
    # 添加边
    for entity1, entity2, rel_type, confidence in filtered_relations:
        if entity1 in node_ids and entity2 in node_ids:
            edges.append({
                'from': node_ids[entity1],
                'to': node_ids[entity2],
                'label': rel_type,
                'width': min(3, confidence * 8),  # 边的宽度
                'title': f"关系类型: {rel_type}\n置信度: {confidence:.2f}",
                'smooth': True
            })
    
    print(f"构建完成: {len(nodes)} 个节点, {len(edges)} 条边")
    
    # 清理内存
    gc.collect()
    
    return nodes, edges, filtered_relations

# 可视化知识图谱
def create_visualization(nodes, edges, output_file='knowledge_graph.html'):
    """创建知识图谱可视化"""
    # 创建网络
    net = Network(height="750px", width="100%", bgcolor="#ffffff", font_color="black", notebook=True)
    
    # 设置物理布局
    options = {
        'physics': {
            'forceAtlas2Based': {
                'gravitationalConstant': -20,
                'centralGravity': 0.01,
                'springLength': 150,
                'springConstant': 0.05
            },
            'maxVelocity': 146,
            'solver': 'forceAtlas2Based',
            'stabilization': {
                'iterations': 100
            }
        }
    }
    net.set_options(json.dumps(options))
    
    # 添加节点
    for node in nodes:
        # 根据实体类型设置不同的颜色
        color_map = {
            '组织': '#FF9999',
            '人物': '#66CCFF',
            '地点': '#99FF99',
            '日期': '#FFFF99',
            '金额': '#FFCC99',
            '百分比': '#CC99FF',
            '数字': '#99CCFF',
            '产品': '#FF99CC',
            '事件': '#CCFF99',
            '财务指标': '#FFCCCC',
            '业务领域': '#CCCCFF',
            '公司': '#FFCC99',
            '人物': '#99CCFF',
            '关键词': '#FF9966',
            '规则实体': '#9999FF'
        }
        color = color_map.get(node['type'], '#CCCCCC')
        
        # 动态设置节点大小
        size = min(15, max(5, node['value'] * 1.5))
        
        net.add_node(
            node['id'], 
            label=node['label'], 
            title=node['title'],
            color=color,
            size=size,
            font={'size': min(14, max(8, node['value'] * 1.2))}
        )
    
    # 添加边
    for edge in edges:
        # 根据关系类型设置不同的颜色
        edge_color_map = {
            '关联': '#FF0000',
            '投资': '#00FF00',
            '合作': '#0000FF',
            '提供': '#FFFF00',
            '拥有': '#FF00FF',
            '属于': '#00FFFF',
            '产生': '#FFA500',
            '影响': '#800080',
            '相关': '#808080'
        }
        color = edge_color_map.get(edge['label'], '#808080')
        
        net.add_edge(
            edge['from'], 
            edge['to'], 
            label=edge['label'],
            title=edge['title'],
            color=color,
            width=edge['width'],
            arrows={'to': {'enabled': True, 'scaleFactor': 1}}
        )
    
    # 保存为HTML文件
    net.save_graph(output_file)
    print(f"知识图谱已保存至: {output_file}")
    return output_file

# app.py需要的主要函数
def extract_entities_relations(chunks):
    """提取实体和关系的主函数，供app.py调用"""
    print("开始提取实体和关系...")
    
    # 初始化停用词
    init_stop_words()
    
    # 合并所有文本块
    combined_text = ' '.join(chunks)
    
    # 构建知识图谱
    nodes, edges, _ = build_knowledge_graph(combined_text)
    
    # 返回app.py期望的格式
    graph_data = {
        'nodes': nodes,
        'edges': edges
    }
    
    print(f"提取完成: {len(nodes)} 个实体, {len(edges)} 个关系")
    return graph_data

def visualize_graph(graph_data, max_nodes=200):
    """可视化知识图谱的主函数，供app.py调用，返回HTML内容"""
    print("开始可视化知识图谱...")
    
    nodes = graph_data.get('nodes', [])
    edges = graph_data.get('edges', [])
    
    # 限制节点数量
    if len(nodes) > max_nodes:
        # 基于节点值进行排序，保留重要的节点
        nodes.sort(key=lambda x: x.get('value', 0), reverse=True)
        selected_nodes = nodes[:max_nodes]
        selected_node_ids = {node['id'] for node in selected_nodes}
        
        # 过滤边，只保留与选中节点相关的边
        filtered_edges = [edge for edge in edges if edge['from'] in selected_node_ids and edge['to'] in selected_node_ids]
        
        nodes = selected_nodes
        edges = filtered_edges
    
    if not nodes or not edges:
        print("无法可视化知识图谱，节点或边数据为空")
        return "<div>无法生成知识图谱：没有足够的节点或边数据</div>"
    
    # 创建网络
    net = Network(height="750px", width="100%", bgcolor="#ffffff", font_color="black", notebook=True)
    
    # 设置物理布局
    options = {
        'physics': {
            'forceAtlas2Based': {
                'gravitationalConstant': -20,
                'centralGravity': 0.01,
                'springLength': 150,
                'springConstant': 0.05
            },
            'maxVelocity': 146,
            'solver': 'forceAtlas2Based',
            'stabilization': {
                'iterations': 100
            }
        }
    }
    net.set_options(json.dumps(options))
    
    # 添加节点
    for node in nodes:
        # 根据实体类型设置不同的颜色
        color_map = {
            '组织': '#FF9999',
            '人物': '#66CCFF',
            '地点': '#99FF99',
            '日期': '#FFFF99',
            '金额': '#FFCC99',
            '百分比': '#CC99FF',
            '数字': '#99CCFF',
            '产品': '#FF99CC',
            '事件': '#CCFF99',
            '财务指标': '#FFCCCC',
            '业务领域': '#CCCCFF',
            '公司': '#FFCC99',
            '人物': '#99CCFF',
            '关键词': '#FF9966',
            '规则实体': '#9999FF'
        }
        color = color_map.get(node['type'], '#CCCCCC')
        
        # 动态设置节点大小
        size = min(15, max(5, node.get('value', 1) * 1.5))
        
        net.add_node(
            node['id'], 
            label=node['label'], 
            title=node.get('title', ''),
            color=color,
            size=size,
            font={'size': min(14, max(8, node.get('value', 1) * 1.2))}
        )
    
    # 添加边
    for edge in edges:
        # 根据关系类型设置不同的颜色
        edge_color_map = {
            '关联': '#FF0000',
            '投资': '#00FF00',
            '合作': '#0000FF',
            '提供': '#FFFF00',
            '拥有': '#FF00FF',
            '属于': '#00FFFF',
            '产生': '#FFA500',
            '影响': '#800080',
            '相关': '#808080'
        }
        color = edge_color_map.get(edge.get('label', ''), '#808080')
        
        net.add_edge(
            edge['from'], 
            edge['to'], 
            label=edge.get('label', ''),
            title=edge.get('title', ''),
            color=color,
            width=edge.get('width', 1),
            arrows={'to': {'enabled': True, 'scaleFactor': 1}}
        )
    
    # 返回HTML内容而不是保存文件
    html_content = net.generate_html()
    print(f"知识图谱可视化生成完成，节点数: {len(nodes)}, 边数: {len(edges)}")
    return html_content

# 初始化
init_stop_words()

# 测试代码
if __name__ == "__main__":
    # 示例文本
    sample_text = "阿里巴巴集团是中国领先的电子商务公司，成立于1999年。阿里巴巴旗下拥有淘宝、天猫等知名电商平台。2014年，阿里巴巴在美国纽约证券交易所上市，股票代码BABA。马云是阿里巴巴集团的创始人，曾任董事局主席。阿里巴巴与蚂蚁金服有密切的合作关系，投资了多家科技公司。阿里巴巴的年度营收超过1万亿元人民币，毛利率保持在30%以上。"
    
    # 测试提取
    entities, relationships, graph_data = extract_entities_relations(sample_text)
    print(f"测试结果: {len(entities)} 个实体, {len(relationships)} 个关系")
    
    # 打印部分关系示例
    for rel in relationships[:5]:
        print(f"关系: {rel['source']} -[{rel['type']}]-> {rel['target']} (置信度: {rel['confidence']:.2f})")
    
    # 测试可视化
    if graph_data and graph_data.get('nodes') and graph_data.get('edges'):
        visualize_graph(graph_data)
    else:
        print("无法构建知识图谱")