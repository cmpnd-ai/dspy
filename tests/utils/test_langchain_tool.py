import importlib

import pytest

if importlib.util.find_spec("langchain_core") is None:
    pytest.skip(reason="langchain_core is not installed", allow_module_level=True)

from langchain_core.tools import BaseTool
from pydantic import BaseModel

import dspy
from dspy.utils.langchain_tool import convert_langchain_tool


@pytest.mark.asyncio
@pytest.mark.extra
async def test_convert_custom_simple_tool():
    from langchain_core.tools import tool

    @tool
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    tool = convert_langchain_tool(add)
    assert tool.name == "add"
    assert tool.desc == "Add two numbers."
    assert tool.args == {"a": {"title": "A", "type": "integer"}, "b": {"title": "B", "type": "integer"}}
    assert tool.arg_types == {"a": int, "b": int}
    assert tool.arg_desc == {"a": "No description provided. (Required)", "b": "No description provided. (Required)"}
    assert await tool.acall(a=1, b=2) == 3


@pytest.mark.asyncio
@pytest.mark.extra
async def test_convert_custom_tool_with_custom_class():
    from langchain_core.tools import tool

    class Profile(BaseModel):
        name: str
        age: int

    @tool
    def get_age(profile: Profile) -> int:
        """Get the age of the profile."""
        return profile.age

    tool = convert_langchain_tool(get_age)
    assert tool.name == "get_age"
    assert tool.desc == "Get the age of the profile."
    assert tool.args == {
        "profile": {
            "title": "Profile",
            "type": "object",
            "properties": {"name": {"title": "Name", "type": "string"}, "age": {"title": "Age", "type": "integer"}},
            "required": ["name", "age"],
        }
    }
    assert tool.arg_types == {"profile": Profile}
    assert tool.arg_desc == {"profile": "No description provided. (Required)"}
    assert await tool.acall(profile=Profile(name="John", age=20)) == 20


@pytest.mark.asyncio
@pytest.mark.extra
async def test_convert_basetool_without_args_schema():
    # LangChain BaseTool allows `args_schema` to be None; the input schema is instead
    # inferred from the `_run` signature. The converter must not crash on such tools.
    class NoSchemaTool(BaseTool):
        name: str = "no_schema_tool"
        description: str = "A tool without an explicit args_schema."

        def _run(self, x: int, flag: bool = False) -> int:
            """Return x when flag is set, otherwise -x."""
            return x if flag else -x

    assert NoSchemaTool().args_schema is None

    tool = convert_langchain_tool(NoSchemaTool())
    assert tool.name == "no_schema_tool"
    assert tool.desc == "A tool without an explicit args_schema."
    assert tool.args == {
        "x": {"title": "X", "type": "integer"},
        "flag": {"default": False, "title": "Flag", "type": "boolean"},
    }
    assert tool.arg_types == {"x": int, "flag": bool}
    assert tool.arg_desc == {"x": "No description provided. (Required)", "flag": "No description provided."}
    assert await tool.acall(x=5, flag=False) == -5
    assert await tool.acall(x=5, flag=True) == 5


@pytest.mark.asyncio
@pytest.mark.extra
async def test_from_langchain_public_api_without_args_schema():
    # The public `Tool.from_langchain` entry point must also handle tools whose
    # `args_schema` is None (the documented bridge for any LangChain BaseTool).
    class NoSchemaTool(BaseTool):
        name: str = "no_schema_tool"
        description: str = "A tool without an explicit args_schema."

        def _run(self, x: int, flag: bool = False) -> int:
            return x if flag else -x

    assert NoSchemaTool().args_schema is None

    tool = dspy.Tool.from_langchain(NoSchemaTool())
    assert tool.name == "no_schema_tool"
    assert tool.args == {
        "x": {"title": "X", "type": "integer"},
        "flag": {"default": False, "title": "Flag", "type": "boolean"},
    }
    assert tool.arg_types == {"x": int, "flag": bool}
    assert await tool.acall(x=7, flag=True) == 7
