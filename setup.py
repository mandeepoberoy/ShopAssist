from setuptools import setup, find_packages

setup(
    name="shopassist",
    version="0.2.0",
    description="Agentic laptop recommendation chatbot (LangChain + LangGraph)",
    packages=find_packages(exclude=["test", "tests"]),
    python_requires=">=3.10",
    install_requires=[
        "langchain>=1.0.0",
        "langchain-openai>=0.3.0",
        "langchain-core>=0.3.0",
        "langgraph>=0.2.0",
        "openai>=1.40.0",
        "pandas>=2.0.0",
        "pydantic>=2.0.0",
        "python-dotenv>=1.0.0",
        "ddgs>=9.0.0",
    ],
    extras_require={
        "dev": ["pytest>=8.0.0"],
    },
)
