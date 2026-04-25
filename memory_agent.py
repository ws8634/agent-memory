#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
短期对话记录 + 长期知识查找 的组合系统
不依赖真实大模型和向量库，所有功能均在内存中实现
"""

import math
from typing import List, Dict, Optional, Tuple


class VectorUtils:
    """向量工具类，提供简单的向量生成和相似度计算"""
    
    VECTOR_DIM = 16
    
    @staticmethod
    def generate_vector(text: str) -> List[float]:
        """
        根据文本生成固定长度的向量
        使用简单规则：基于字符编码的哈希值，相同字符贡献到相同维度
        """
        vector = [0.0] * VectorUtils.VECTOR_DIM
        
        for char in text:
            char_code = ord(char)
            idx = char_code % VectorUtils.VECTOR_DIM
            vector[idx] += (char_code % 100) / 10.0
        
        norm = math.sqrt(sum(v * v for v in vector))
        if norm > 0:
            vector = [v / norm for v in vector]
        
        return vector
    
    @staticmethod
    def cosine_similarity(v1: List[float], v2: List[float]) -> float:
        """计算两个向量的余弦相似度"""
        if len(v1) != len(v2):
            return 0.0
        
        dot_product = sum(a * b for a, b in zip(v1, v2))
        norm1 = math.sqrt(sum(a * a for a in v1))
        norm2 = math.sqrt(sum(b * b for b in v2))
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)


class ShortTermMemory:
    """短期对话记忆，保存近期对话记录"""
    
    DEFAULT_MAX_ROUNDS = 5
    
    def __init__(self, max_rounds: int = DEFAULT_MAX_ROUNDS):
        self.max_rounds = max_rounds
        self.conversations: List[Dict] = []
    
    def add_message(self, role: str, content: str):
        """添加一条对话消息"""
        self.conversations.append({
            "role": role,
            "content": content
        })
        
        self._check_and_clean()
    
    def _check_and_clean(self):
        """检查并清理超出上限的对话"""
        while len(self.conversations) > self.max_rounds * 2:
            removed = self.conversations.pop(0)
            print(f"[短期记忆] 超出上限，删除最早记录: {removed}")
    
    def get_context(self) -> List[Dict]:
        """获取当前所有对话记录"""
        return list(self.conversations)
    
    def get_current_count(self) -> int:
        """获取当前对话消息数量"""
        return len(self.conversations)
    
    def get_max_count(self) -> int:
        """获取最大允许的消息数量"""
        return self.max_rounds * 2
    
    def clear(self):
        """清空所有对话记录"""
        self.conversations = []


class KnowledgeItem:
    """长期知识条目"""
    
    def __init__(self, kid: int, content: str, vector: Optional[List[float]] = None):
        self.kid = kid
        self.content = content
        self.vector = vector if vector else VectorUtils.generate_vector(content)
    
    def to_dict(self) -> Dict:
        return {
            "id": self.kid,
            "content": self.content,
            "vector": self.vector
        }


class LongTermMemory:
    """长期知识记忆，存储知识库并支持向量检索"""
    
    DEFAULT_MAX_ITEMS = 10
    DEFAULT_TOP_K = 3
    
    def __init__(self, max_items: int = DEFAULT_MAX_ITEMS, top_k: int = DEFAULT_TOP_K):
        self.max_items = max_items
        self.top_k = top_k
        self.knowledge: Dict[int, KnowledgeItem] = {}
        self.next_id = 1
    
    def add_knowledge(self, content: str, kid: Optional[int] = None) -> int:
        """
        添加新知识
        可以指定ID，否则自动递增
        """
        if kid is None:
            kid = self.next_id
            self.next_id = max(self.next_id, kid + 1)
        else:
            if kid >= self.next_id:
                self.next_id = kid + 1
        
        if kid in self.knowledge:
            print(f"[长期记忆] 更新知识 ID={kid}")
        else:
            print(f"[长期记忆] 添加新知识 ID={kid}")
        
        self.knowledge[kid] = KnowledgeItem(kid, content)
        
        self._check_and_clean()
        
        return kid
    
    def _check_and_clean(self):
        """检查并清理超出上限的知识"""
        while len(self.knowledge) > self.max_items:
            sorted_ids = sorted(self.knowledge.keys())
            oldest_id = sorted_ids[0]
            removed = self.knowledge.pop(oldest_id)
            print(f"[长期记忆] 超出上限，删除最早知识 ID={oldest_id}: {removed.content[:30]}...")
    
    def search(self, query: str, top_k: Optional[int] = None) -> List[Tuple[KnowledgeItem, float]]:
        """
        根据查询文本检索相关知识
        返回排序后的结果列表：(知识条目, 相似度分数)
        """
        k = top_k if top_k else self.top_k
        query_vector = VectorUtils.generate_vector(query)
        
        results = []
        for kid, item in self.knowledge.items():
            similarity = VectorUtils.cosine_similarity(query_vector, item.vector)
            results.append((item, similarity))
        
        results.sort(key=lambda x: x[1], reverse=True)
        
        return results[:k]
    
    def get_all_knowledge(self) -> List[KnowledgeItem]:
        """获取所有知识"""
        return list(self.knowledge.values())
    
    def get_count(self) -> int:
        """获取当前知识数量"""
        return len(self.knowledge)
    
    def get_max_count(self) -> int:
        """获取最大知识数量"""
        return self.max_items
    
    def clear(self):
        """清空所有知识"""
        self.knowledge = {}
        self.next_id = 1


class MockModel:
    """模拟的大模型，用简单函数代替"""
    
    def generate_response(self, context: List[Dict], retrieved_knowledge: List[Tuple[KnowledgeItem, float]]) -> str:
        """
        根据上下文和检索到的知识生成回复
        这是一个模拟实现，不依赖真实大模型
        """
        if not context:
            return "你好！我能帮你做什么？"
        
        last_user_msg = None
        for msg in reversed(context):
            if msg["role"] == "user":
                last_user_msg = msg["content"]
                break
        
        if not last_user_msg:
            return "请告诉我你的问题。"
        
        knowledge_info = ""
        if retrieved_knowledge:
            knowledge_texts = [item[0].content for item in retrieved_knowledge]
            knowledge_info = f"（参考知识：{' | '.join(knowledge_texts[:2])}）"
        
        if "天气" in last_user_msg:
            return f"根据当前系统时间，今天天气晴朗，温度适宜。{knowledge_info}"
        elif "时间" in last_user_msg:
            return f"现在是演示模式，无法获取真实时间，但系统运行正常。{knowledge_info}"
        elif "知识" in last_user_msg or "知道" in last_user_msg:
            return f"我可以帮你检索知识库中的信息。{knowledge_info}"
        elif "你好" in last_user_msg or "hi" in last_user_msg.lower():
            return f"你好！很高兴为你服务。我可以回答你的问题，也能检索长期记忆中的知识。{knowledge_info}"
        else:
            return f"这是一个模拟回复，针对你的问题：'{last_user_msg}'。{knowledge_info}"


class MemoryAgent:
    """完整的记忆系统代理，整合短期和长期记忆"""
    
    def __init__(
        self,
        short_term_max_rounds: int = ShortTermMemory.DEFAULT_MAX_ROUNDS,
        long_term_max_items: int = LongTermMemory.DEFAULT_MAX_ITEMS,
        retrieval_top_k: int = LongTermMemory.DEFAULT_TOP_K
    ):
        self.short_term = ShortTermMemory(max_rounds=short_term_max_rounds)
        self.long_term = LongTermMemory(max_items=long_term_max_items, top_k=retrieval_top_k)
        self.model = MockModel()
        
        print("=" * 60)
        print("记忆系统代理初始化完成")
        print(f"短期对话上限：{short_term_max_rounds} 轮（{short_term_max_rounds * 2} 条消息）")
        print(f"长期知识上限：{long_term_max_items} 条")
        print(f"检索返回数量：{retrieval_top_k} 条")
        print(f"向量维度：{VectorUtils.VECTOR_DIM}")
        print("=" * 60)
    
    def add_initial_knowledge(self):
        """添加预设的初始知识"""
        print("\n[初始化] 添加预设知识到长期记忆...")
        self.long_term.add_knowledge("北京是中国的首都，拥有悠久的历史和丰富的文化遗产。")
        self.long_term.add_knowledge("上海是中国最大的城市，也是重要的经济中心和金融中心。")
        self.long_term.add_knowledge("天气晴朗时适合户外活动，建议做好防晒措施。")
        self.long_term.add_knowledge("Python是一种流行的编程语言，以其简洁的语法而闻名。")
        self.long_term.add_knowledge("人工智能是计算机科学的一个分支，致力于模拟智能行为。")
        print(f"[初始化] 已添加 {self.long_term.get_count()} 条知识")
    
    def process_user_input(self, user_input: str) -> str:
        """
        处理用户输入的完整流程：
        1. 根据输入生成查询向量
        2. 从长期知识检索相关内容
        3. 拼接检索结果和近期对话
        4. 传给模拟模型获取回复
        5. 保存对话到短期记忆
        """
        print("\n" + "-" * 60)
        print(f"[用户输入] {user_input}")
        
        print("\n[步骤1] 生成查询向量...")
        query_vector = VectorUtils.generate_vector(user_input)
        print(f"查询向量: {[round(v, 4) for v in query_vector[:5]]}...")
        
        print("\n[步骤2] 检索长期知识...")
        retrieved = self.long_term.search(user_input)
        print(f"检索到 {len(retrieved)} 条相关知识：")
        for i, (item, score) in enumerate(retrieved, 1):
            print(f"  {i}. ID={item.kid}, 相似度={score:.4f}")
            print(f"     内容: {item.content}")
        
        print("\n[步骤3] 获取近期对话记录...")
        current_context = self.short_term.get_context()
        print(f"当前对话记录数量: {len(current_context)}")
        if current_context:
            for msg in current_context:
                print(f"  [{msg['role']}]: {msg['content'][:50]}{'...' if len(msg['content']) > 50 else ''}")
        
        self.short_term.add_message("user", user_input)
        
        print("\n[步骤4] 调用模拟模型生成回复...")
        response = self.model.generate_response(
            context=self.short_term.get_context(),
            retrieved_knowledge=retrieved
        )
        
        self.short_term.add_message("assistant", response)
        
        print(f"\n[助手回复] {response}")
        print("-" * 60)
        
        return response
    
    def add_new_knowledge(self, content: str, kid: Optional[int] = None) -> int:
        """手动添加新知识"""
        return self.long_term.add_knowledge(content, kid)
    
    def get_stats(self) -> Dict:
        """获取系统状态统计"""
        return {
            "short_term_count": self.short_term.get_current_count(),
            "short_term_max": self.short_term.get_max_count(),
            "long_term_count": self.long_term.get_count(),
            "long_term_max": self.long_term.get_max_count(),
            "retrieval_top_k": self.long_term.top_k
        }


def run_demo():
    """运行演示程序"""
    print("=" * 60)
    print("短期对话记录 + 长期知识查找 演示程序")
    print("=" * 60)
    
    agent = MemoryAgent(
        short_term_max_rounds=3,
        long_term_max_items=10,
        retrieval_top_k=3
    )
    
    agent.add_initial_knowledge()
    
    print("\n" + "=" * 60)
    print("开始对话演示（至少两轮对话）")
    print("=" * 60)
    
    print("\n" + "#" * 60)
    print("# 第一轮对话")
    print("#" * 60)
    agent.process_user_input("你好！请介绍一下你自己。")
    
    print("\n" + "#" * 60)
    print("# 第二轮对话（应匹配到预设知识）")
    print("#" * 60)
    agent.process_user_input("能告诉我关于北京的信息吗？")
    
    print("\n" + "#" * 60)
    print("# 第三轮对话")
    print("#" * 60)
    agent.process_user_input("今天天气怎么样？")
    
    print("\n" + "#" * 60)
    print("# 第四轮对话（测试短期记忆上限）")
    print("#" * 60)
    agent.process_user_input("你能帮我学习Python吗？")
    
    print("\n" + "#" * 60)
    print("# 第五轮对话（测试短期记忆自动清理）")
    print("#" * 60)
    agent.process_user_input("什么是人工智能？")
    
    print("\n" + "#" * 60)
    print("# 测试长期记忆添加和自动清理")
    print("#" * 60)
    
    print("\n[测试] 添加新知识，测试自动递增ID...")
    new_id = agent.add_new_knowledge("机器学习是人工智能的一个子集，专注于数据驱动的学习方法。")
    print(f"新知识ID: {new_id}")
    
    print(f"\n[测试] 当前长期知识数量: {agent.long_term.get_count()}")
    print(f"[测试] 长期知识上限: {agent.long_term.get_max_count()}")
    
    print("\n[测试] 添加更多知识以触发自动清理...")
    for i in range(5):
        agent.add_new_knowledge(f"测试知识条目 #{i+1}，用于验证自动清理功能是否正常工作。")
    
    print(f"\n[测试] 清理后长期知识数量: {agent.long_term.get_count()}")
    
    print("\n" + "=" * 60)
    print("演示结束")
    print("=" * 60)
    
    print("\n[最终状态]")
    stats = agent.get_stats()
    print(f"短期记忆: {stats['short_term_count']}/{stats['short_term_max']} 条消息")
    print(f"长期记忆: {stats['long_term_count']}/{stats['long_term_max']} 条知识")
    print(f"检索数量: {stats['retrieval_top_k']} 条")
    
    print("\n" + "=" * 60)
    print("配置说明：")
    print(f"  短期对话上限：{agent.short_term.max_rounds} 轮（{agent.short_term.max_rounds * 2} 条消息）")
    print(f"  长期知识上限：{agent.long_term.max_items} 条")
    print(f"  检索返回数量：{agent.long_term.top_k} 条")
    print(f"  向量维度：{VectorUtils.VECTOR_DIM}")
    print(f"  向量生成方式：基于文本字符编码的简单哈希规则")
    print("=" * 60)


if __name__ == "__main__":
    run_demo()
