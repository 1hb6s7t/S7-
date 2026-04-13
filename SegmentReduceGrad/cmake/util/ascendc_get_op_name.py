#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
"""

import configparser
import argparse
import sys


def args_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-i", "--ini-file", help="op info ini."
    )
    return parser.parse_args()

if __name__ == "__main__":
    args = args_parse()
    if not args.ini_file:
        sys.exit(1)
    
    op_config = configparser.ConfigParser()
    op_config.read(args.ini_file)
    
    for section in op_config.sections():
        # configparser 默认会将键名转换为小写
        # 尝试多种可能的键名格式
        op_file = None
        for key_name in ["opfile.value", "opFile.value", "opFile", "opfile"]:
            try:
                op_file = op_config.get(section, key_name)
                break
            except (configparser.NoOptionError, KeyError):
                continue
        
        if op_file:
            print(f"{section}-{op_file}")
