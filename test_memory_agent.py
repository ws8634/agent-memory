#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pytest 测试用例
验证对话上限自动清理、检索结果数量和排序是否正常
"""

import pytest
from memory_agent import (
    VectorUtils,
    ShortTermMemory,
    LongTermMemory,
    KnowledgeItem,
    MockModel,
    MemoryAgent
)


class TestVectorUtils:
    """测试向量工具类"""
    
    def test_generate_vector_dimension(self):
        """测试生成向量的维度是否正确"""
        text = "测试文本"
        vector = VectorUtils.generate_vector(text)
        assert len(vector) == VectorUtils.VECTOR_DIM
    
    def test_generate_vector_normalized(self):
        """测试生成的向量是否归一化"""
        text = "测试文本"
        vector = VectorUtils.generate_vector(text)
        norm = sum(v * v for v in vector)
        assert abs(norm - 1.0) < 0.0001
    
    def test_cosine_similarity_identical(self):
        """测试相同向量的余弦相似度"""
        v1 = [1.0, 0.0, 0.0]
        v2 = [1.0, 0.0, 0.0]
        similarity = VectorUtils.cosine_similarity(v1, v2)
        assert similarity == 1.0
    
    def test_cosine_similarity_opposite(self):
        """测试相反向量的余弦相似度"""
        v1 = [1.0, 0.0]
        v2 = [-1.0, 0.0]
        similarity = VectorUtils.cosine_similarity(v1, v2)
        assert similarity == -1.0
    
    def test_cosine_similarity_perpendicular(self):
        """测试垂直向量的余弦相似度"""
        v1 = [1.0, 0.0]
        v2 = [0.0, 1.0]
        similarity = VectorUtils.cosine_similarity(v1, v2)
        assert similarity == 0.0


class TestShortTermMemory:
    """测试短期记忆"""
    
    def test_initial_empty(self):
        """测试初始状态为空"""
        stm = ShortTermMemory(max_rounds=3)
        assert stm.get_current_count() == 0
        assert stm.get_max_count() == 6
    
    def test_add_message(self):
        """测试添加消息"""
        stm = ShortTermMemory(max_rounds=3)
        stm.add_message("user", "你好")
        assert stm.get_current_count() == 1
        
        context = stm.get_context()
        assert len(context) == 1
        assert context[0]["role"] == "user"
        assert context[0]["content"] == "你好"
    
    def test_auto_cleanup_by_rounds(self):
        """测试按轮数自动清理"""
        max_rounds = 2
        stm = ShortTermMemory(max_rounds=max_rounds)
        max_messages = max_rounds * 2
        
        for i in range(max_messages + 2):
            role = "user" if i % 2 == 0 else "assistant"
            stm.add_message(role, f"消息 {i}")
        
        assert stm.get_current_count() == max_messages
        
        context = stm.get_context()
        assert len(context) == max_messages
        assert "消息 2" in context[0]["content"]
        assert "消息 3" in context[1]["content"]
    
    def test_clear(self):
        """测试清空功能"""
        stm = ShortTermMemory(max_rounds=3)
        stm.add_message("user", "测试")
        assert stm.get_current_count() == 1
        
        stm.clear()
        assert stm.get_current_count() == 0


class TestLongTermMemory:
    """测试长期记忆"""
    
    def test_initial_empty(self):
        """测试初始状态为空"""
        ltm = LongTermMemory(max_items=10, top_k=3)
        assert ltm.get_count() == 0
        assert ltm.get_max_count() == 10
    
    def test_add_knowledge_auto_id(self):
        """测试自动生成ID添加知识"""
        ltm = LongTermMemory(max_items=10, top_k=3)
        
        kid1 = ltm.add_knowledge("知识1")
        kid2 = ltm.add_knowledge("知识2")
        
        assert kid1 == 1
        assert kid2 == 2
        assert ltm.get_count() == 2
    
    def test_add_knowledge_manual_id(self):
        """测试手动指定ID添加知识"""
        ltm = LongTermMemory(max_items=10, top_k=3)
        
        kid1 = ltm.add_knowledge("知识1", kid=5)
        kid2 = ltm.add_knowledge("知识2")
        
        assert kid1 == 5
        assert kid2 == 6
        assert ltm.get_count() == 2
    
    def test_search_returns_correct_count(self):
        """测试检索返回数量正确"""
        ltm = LongTermMemory(max_items=10, top_k=2)
        
        for i in range(5):
            ltm.add_knowledge(f"知识 {i}")
        
        results = ltm.search("测试查询")
        assert len(results) == 2
    
    def test_search_results_sorted(self):
        """测试检索结果按相似度排序"""
        ltm = LongTermMemory(max_items=10, top_k=5)
        
        ltm.add_knowledge("北京是中国的首都")
        ltm.add_knowledge("上海是中国最大的城市")
        ltm.add_knowledge("Python是一种编程语言")
        
        results = ltm.search("北京")
        
        assert len(results) == 3
        
        scores = [score for _, score in results]
        assert scores == sorted(scores, reverse=True)
    
    def test_auto_cleanup_when_full(self):
        """测试知识数量超出上限时自动清理"""
        max_items = 3
        ltm = LongTermMemory(max_items=max_items, top_k=2)
        
        for i in range(5):
            ltm.add_knowledge(f"知识 {i}")
        
        assert ltm.get_count() == max_items
        
        all_knowledge = ltm.get_all_knowledge()
        ids = [k.kid for k in all_knowledge]
        assert 1 not in ids
        assert 2 not in ids
        assert 3 in ids
        assert 4 in ids
        assert 5 in ids
    
    def test_clear(self):
        """测试清空功能"""
        ltm = LongTermMemory(max_items=10, top_k=3)
        ltm.add_knowledge("测试知识")
        assert ltm.get_count() == 1
        
        ltm.clear()
        assert ltm.get_count() == 0


class TestMockModel:
    """测试模拟模型"""
    
    def test_generate_response_basic(self):
        """测试基本回复生成"""
        model = MockModel()
        
        context = [{"role": "user", "content": "你好"}]
        response = model.generate_response(context, [])
        
        assert isinstance(response, str)
        assert len(response) > 0
    
    def test_generate_response_with_knowledge(self):
        """测试带知识的回复生成"""
        model = MockModel()
        
        context = [{"role": "user", "content": "关于北京"}]
        knowledge = [
            (KnowledgeItem(1, "北京是中国的首都"), 0.9),
            (KnowledgeItem(2, "北京有天安门"), 0.8)
        ]
        
        response = model.generate_response(context, knowledge)
        
        assert isinstance(response, str)
        assert "北京" in response


class TestMemoryAgent:
    """测试完整的记忆代理"""
    
    def test_initialization(self):
        """测试初始化"""
        agent = MemoryAgent(
            short_term_max_rounds=3,
            long_term_max_items=10,
            retrieval_top_k=3
        )
        
        stats = agent.get_stats()
        assert stats["short_term_count"] == 0
        assert stats["short_term_max"] == 6
        assert stats["long_term_count"] == 0
        assert stats["long_term_max"] == 10
        assert stats["retrieval_top_k"] == 3
    
    def test_add_initial_knowledge(self):
        """测试添加初始知识"""
        agent = MemoryAgent(
            short_term_max_rounds=3,
            long_term_max_items=10,
            retrieval_top_k=3
        )
        
        agent.add_initial_knowledge()
        
        stats = agent.get_stats()
        assert stats["long_term_count"] == 5
    
    def test_process_user_input_flow(self):
        """测试完整的用户输入处理流程"""
        agent = MemoryAgent(
            short_term_max_rounds=3,
            long_term_max_items=10,
            retrieval_top_k=3
        )
        
        agent.add_initial_knowledge()
        
        response1 = agent.process_user_input("你好")
        stats1 = agent.get_stats()
        
        assert stats1["short_term_count"] == 2
        
        response2 = agent.process_user_input("关于北京的信息")
        stats2 = agent.get_stats()
        
        assert stats2["short_term_count"] == 4
        assert isinstance(response2, str)
    
    def test_short_term_cleanup_during_conversation(self):
        """测试对话过程中短期记忆自动清理"""
        max_rounds = 2
        agent = MemoryAgent(
            short_term_max_rounds=max_rounds,
            long_term_max_items=10,
            retrieval_top_k=3
        )
        
        for i in range(5):
            agent.process_user_input(f"问题 {i}")
        
        stats = agent.get_stats()
        assert stats["short_term_count"] == max_rounds * 2
    
    def test_add_new_knowledge(self):
        """测试手动添加新知识"""
        agent = MemoryAgent(
            short_term_max_rounds=3,
            long_term_max_items=10,
            retrieval_top_k=3
        )
        
        kid = agent.add_new_knowledge("这是新添加的知识")
        
        assert kid == 1
        assert agent.long_term.get_count() == 1
    
    def test_long_term_cleanup(self):
        """测试长期记忆自动清理"""
        max_items = 5
        agent = MemoryAgent(
            short_term_max_rounds=3,
            long_term_max_items=max_items,
            retrieval_top_k=3
        )
        
        for i in range(10):
            agent.add_new_knowledge(f"知识 {i}")
        
        stats = agent.get_stats()
        assert stats["long_term_count"] == max_items


class TestIntegration:
    """集成测试"""
    
    def test_full_demo_flow(self):
        """测试完整演示流程"""
        agent = MemoryAgent(
            short_term_max_rounds=3,
            long_term_max_items=10,
            retrieval_top_k=3
        )
        
        agent.add_initial_knowledge()
        
        response1 = agent.process_user_input("你好！请介绍一下你自己。")
        assert "你好" in response1 or "很高兴" in response1
        
        response2 = agent.process_user_input("能告诉我关于北京的信息吗？")
        assert "北京" in response2
        
        response3 = agent.process_user_input("今天天气怎么样？")
        assert "天气" in response3
        
        stats = agent.get_stats()
        assert stats["short_term_count"] == 6
        assert stats["long_term_count"] == 5
    
    def test_search_relevance(self):
        """测试检索相关性"""
        agent = MemoryAgent(
            short_term_max_rounds=3,
            long_term_max_items=10,
            retrieval_top_k=3
        )
        
        agent.add_new_knowledge("北京是中国的首都，历史悠久")
        agent.add_new_knowledge("上海是经济中心，现代化大都市")
        agent.add_new_knowledge("Python是流行的编程语言")
        
        results = agent.long_term.search("北京 首都")
        
        assert len(results) == 3
        assert "北京" in results[0][0].content
        assert results[0][1] >= results[1][1] >= results[2][1]
