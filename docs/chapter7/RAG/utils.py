#!/usr/bin/env python
# -*- coding: utf-8 -*-
'''
@File    :   utils.py
@Time    :   2025/06/20 13:50:47
@Author  :   不要葱姜蒜
@Version :   1.1
@Desc    :   None
'''

import os
from typing import Dict, List, Optional, Tuple, Union

import PyPDF2
import markdown
import json
from tqdm import tqdm
import tiktoken
from bs4 import BeautifulSoup
import re

enc = tiktoken.get_encoding("cl100k_base")


class ReadFiles:
    """
    class to read files
    """

    def __init__(self, path: str) -> None:
        self._path = path
        self.file_list = self.get_files()

    def get_files(self):
        # args：dir_path，目标文件夹路径
        file_list = []
        for filepath, dirnames, filenames in os.walk(self._path):
            # os.walk 函数将递归遍历指定文件夹
            for filename in filenames:
                # 通过后缀名判断文件类型是否满足要求
                if filename.endswith(".md"):
                    # 如果满足要求，将其绝对路径加入到结果列表
                    file_list.append(os.path.join(filepath, filename))
                elif filename.endswith(".txt"):
                    file_list.append(os.path.join(filepath, filename))
                elif filename.endswith(".pdf"):
                    file_list.append(os.path.join(filepath, filename))
        return file_list

    def get_content(self, max_token_len: int = 600, cover_content: int = 150):
        docs = []
        # 读取文件内容
        for file in self.file_list:
            content = self.read_file_content(file)
            chunk_content = self.get_chunk(
                content, max_token_len=max_token_len, cover_content=cover_content)
            docs.extend(chunk_content)
        return docs

    @classmethod
    def get_chunk(cls, text: str, max_token_len: int = 600, cover_content: int = 150):
        if not 0 <= cover_content < max_token_len:
            raise ValueError("需要满足 0 <= cover_content < max_token_len")

        chunks = []
        pos = 0  # 下一段新内容在原文中的起始字符位置
        overlap = ""
        while pos < len(text):
            # 只编码当前窗口，英文等场景下按需扩大窗口，避免反复编码整篇文档。
            size = max_token_len
            while True:
                chunk = overlap + text[pos:pos + size]
                tokens = enc.encode_ordinary(chunk)
                if len(tokens) > max_token_len:
                    # 一个中文字符可能跨多个 token。未解码的字符留在原文中供下一块读取。
                    chunk = enc.decode(tokens[:max_token_len], errors="ignore")
                    newline = chunk.rfind("\n", len(overlap))
                    if newline > len(overlap):
                        chunk = chunk[:newline + 1]
                    # 截断后分词可能改变，按实际输出复核上限。
                    while len(enc.encode_ordinary(chunk)) > max_token_len:
                        chunk = chunk[:-1]
                    break
                if pos + size >= len(text):
                    break
                size *= 2

            # 重叠内容不能挤掉所有新内容，至少要能放下一个完整字符。
            if len(chunk) <= len(overlap):
                if overlap:
                    overlap = ""
                    continue
                raise ValueError("max_token_len 太小，无法容纳下一个完整字符")

            chunks.append(chunk)
            pos += len(chunk) - len(overlap)
            if cover_content and pos < len(text):
                tail = enc.encode_ordinary(chunk)[-cover_content:]
                overlap = enc.decode(tail, errors="ignore")
                while len(enc.encode_ordinary(overlap)) > cover_content:
                    overlap = overlap[1:]

        return chunks

    @classmethod
    def read_file_content(cls, file_path: str):
        # 根据文件扩展名选择读取方法
        if file_path.endswith('.pdf'):
            return cls.read_pdf(file_path)
        elif file_path.endswith('.md'):
            return cls.read_markdown(file_path)
        elif file_path.endswith('.txt'):
            return cls.read_text(file_path)
        else:
            raise ValueError("Unsupported file type")

    @classmethod
    def read_pdf(cls, file_path: str):
        # 读取PDF文件
        with open(file_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            text = ""
            for page_num in range(len(reader.pages)):
                text += reader.pages[page_num].extract_text()
            return text

    @classmethod
    def read_markdown(cls, file_path: str):
        # 读取Markdown文件
        with open(file_path, 'r', encoding='utf-8') as file:
            md_text = file.read()
            html_text = markdown.markdown(md_text)
            # 使用BeautifulSoup从HTML中提取纯文本
            soup = BeautifulSoup(html_text, 'html.parser')
            plain_text = soup.get_text()
            # 使用正则表达式移除网址链接
            text = re.sub(r'http\S+', '', plain_text) 
            return text

    @classmethod
    def read_text(cls, file_path: str):
        # 读取文本文件
        with open(file_path, 'r', encoding='utf-8') as file:
            return file.read()


class Documents:
    """
        获取已分好类的json格式文档
    """
    def __init__(self, path: str = '') -> None:
        self.path = path
    
    def get_content(self):
        with open(self.path, mode='r', encoding='utf-8') as f:
            content = json.load(f)
        return content
