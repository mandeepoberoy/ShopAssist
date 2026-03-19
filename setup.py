from setuptools import setup, find_packages

setup(
    name="shopassist",
    version="0.1.0",
    description="Conversational laptop recommendation chatbot powered by OpenAI",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "openai>=1.0.0",
        "pandas>=1.5.0",
        "python-dotenv>=1.0.0",
        "selenium>=4.0.0",
        "webdriver-manager>=4.0.0",
    ],
    extras_require={
        "dev": ["pytest>=7.0.0"],
    },
)
