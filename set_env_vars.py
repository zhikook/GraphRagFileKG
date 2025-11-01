#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
环境变量设置脚本

此脚本用于快速设置应用所需的环境变量，特别是阿里百炼API密钥。
您可以运行此脚本来设置环境变量，而不需要手动设置。
"""

import os
import json
import subprocess
import sys

# 配置文件路径
CONFIG_FILE = "ali_bailian_config.json"

def load_config():
    """从配置文件加载API凭证"""
    if not os.path.exists(CONFIG_FILE):
        print(f"错误: 配置文件 {CONFIG_FILE} 不存在")
        print("请先创建配置文件并填写API凭证")
        return None
    
    with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
        try:
            config = json.load(f)
            return config
        except json.JSONDecodeError as e:
            print(f"错误: 配置文件格式不正确 - {e}")
            return None

def set_env_vars(config):
    """设置环境变量"""
    # 检查必要的配置项
    required_fields = ['access_id', 'access_key']
    for field in required_fields:
        if field not in config or config[field].startswith('your_'):
            print(f"错误: 配置文件中的 {field} 未正确设置")
            return False
    
    # 设置环境变量
    os.environ["ALI_BAILIAN_ACCESS_ID"] = config['access_id']
    os.environ["ALI_BAILIAN_ACCESS_KEY"] = config['access_key']
    
    print("✅ 环境变量设置成功:")
    print(f"  - ALI_BAILIAN_ACCESS_ID: {config['access_id'][:4]}****{config['access_id'][-4:]}")
    print(f"  - ALI_BAILIAN_ACCESS_KEY: {'*' * 8}{config['access_key'][-4:]}")
    
    return True

def print_usage():
    """打印使用说明"""
    print("环境变量设置脚本")
    print("================")
    print("使用方法:")
    print(f"  python {os.path.basename(__file__)}")
    print("  python {os.path.basename(__file__)} --run-app  # 设置环境变量并运行Streamlit应用")
    print()
    print("说明:")
    print("  1. 请确保 ali_bailian_config.json 文件存在并包含有效的API凭证")
    print("  2. 此脚本将设置阿里百炼API所需的环境变量")
    print("  3. 使用 --run-app 参数可以在设置环境变量后直接运行Streamlit应用")
    print()

if __name__ == "__main__":
    print_usage()
    
    # 加载配置
    config = load_config()
    if not config:
        sys.exit(1)
    
    # 设置环境变量
    if set_env_vars(config):
        # 检查是否需要运行应用
        if len(sys.argv) > 1 and sys.argv[1] == "--run-app":
            print("\n🚀 正在启动Streamlit应用...")
            try:
                # 使用当前Python环境运行Streamlit应用
                subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"])
            except KeyboardInterrupt:
                print("\n应用已停止")
            except Exception as e:
                print(f"运行应用时出错: {e}")
    else:
        sys.exit(1)