import json
import pickle
import random
from typing import Any, Optional


import pandas as pd
import numpy as np
import torch


def print_all_dataframe():
    """
    print pandas.DataFrame时打印所有数据，不再折叠
    """
    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_rows', None)
    pd.set_option('max_colwidth', 200)
    pd.set_option('expand_frame_repr', False)
    pass


def plt_seaborn_style():
    """
    seaborn风格
    """
    import seaborn
    seaborn.set()


def plt_show_chinese():
    """
    matplotlib显示中文
    """
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False


def get_value(dict_or_list, *keys, default=None, raise_err=True):
    """
    递归获取dict或list中的一个元素

    Parameters
    ----------
    dict_or_list : Union[Dict, List]
        Dict或List对象
    *keys : key
        键, 可以是多个
    default : Any
        默认值
    raise_err : bool
        是否抛出异常。若raise_err=True，仅当key不存在且default=None时，才抛出KeyError异常

    Returns
    -------
    value : Any
        *keys对应的值

    Examples
    --------
    >>> data = {
    >>>    "同学": [
    >>>        {
    >>>            "姓名": "张三",
    >>>            "性别": "男"
    >>>        },
    >>>        {
    >>>            "姓名": "李四",
    >>>            "性别": "女"
    >>>        }
    >>>    ]
    >>>}
    >>>get_value(data, '同学', 1, '姓名', default='-')
    李四
    >>>get_value(data, '同学', 0)
    {
        "姓名": "张三",
        "性别": "男"
    }
    """
    value = dict_or_list
    for key in keys:
        if value is None:
            break

        if isinstance(value, dict):
            value = value.get(key, None)
        elif isinstance(value, list):
            value = value[key] if isinstance(key, int) and len(value) > key else None
        else:
            value = None
    if value is None:
        if raise_err and default is None:
            raise KeyError('未找到key=({})'.format(keys))
        value = default
    return value


def read_json(file_path: str, encoding='utf-8') -> dict:
    """
    读取Json文件

    Parameters
    ----------
    file_path : str
        文件路径
    encoding : str
        编码，默认utf-8

    Returns
    -------
    data_like_dict : dict
        返回dict字典格式
    """
    with open(file_path, 'r', encoding=encoding) as file:
        data = json.load(file)
    return data


def save_json(data: dict, file_path: str, indent: Optional[int] = 4, encoding='utf-8'):
    """
    保存字典为json文件

    Parameters
    ----------
    data : Dict
        待存储的字典
    file_path : str
        文件路径
    indent : int
        缩进空格数
    encoding : str
        编码，默认utf-8
    """
    with open(file_path, 'w', encoding=encoding) as file:
        json.dump(data, file, indent=indent, ensure_ascii=False)
    pass


def seed_everything(seed: int):
    """
    设置随机种子

    Parameters
    ----------
    seed : int
        种子
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    pass


def read_csv(data_path: str) -> pd.DataFrame:
    return pd.read_csv(data_path, encoding="utf-8", index_col=None)


def save_csv(dataframe: pd.DataFrame, data_path: str):
    dataframe.to_csv(data_path, encoding="utf-8", index=False)


def save_object(data: Any, data_path: str):
    with open(data_path, "wb") as file:
        pickle.dump(data, file)


def read_object(data_path: str) -> Any:
    with open(data_path, "rb") as file:
        data = pickle.load(file)
    return data
