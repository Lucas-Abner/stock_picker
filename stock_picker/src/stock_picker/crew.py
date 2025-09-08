from crewai import Agent, Task, Crew, Process, LLM
from crewai.project import CrewBase, agent, task, crew
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai_tools import ScrapeWebsiteTool
from typing import List
from pydantic import BaseModel, Field
from crewai.memory import LongTermMemory
from crewai.memory.storage.ltm_sqlite_storage import LTMSQLiteStorage
import os
from dotenv import load_dotenv

# Carregar .env e forçar chave falsa para OpenAI
load_dotenv(override=True)
os.environ["OPENAI_API_KEY"] = "sk-fake-key-for-crewai"

class TrendingCompany(BaseModel):
    """Model for trending company information"""

    name:str = Field(description="Name of the company")
    ticker: str = Field(description="Stock ticker symbol")
    reason: str = Field(description="Reason this company is trending in the news")

class TrendingCompanyList(BaseModel):
    """List of multiple trending companies that are in the news"""
    companies: List[TrendingCompany] = Field(description="List of trending companies in the news")

class TrendingCompanyResearch(BaseModel):
    """Detailed research on a company"""

    name:str=Field(description="Name of the company")
    market_position:str=Field(description="Current market position and companies trending in the news")
    future_outlook:str=Field(description="Future outlook and growth prospects")
    investiment_potential:str=Field(description="Investment potential and suitability for investment")

class TrendingCompanyResearchList(BaseModel):
    """List of detailed research on multiple companies"""
    research_list: List[TrendingCompanyResearch] = Field(description="Comprehensive reseach on all the trending companies")

@CrewBase
class StockPicker():
    """StockPicker crew"""

    agents: List[BaseAgent]
    tasks: List[Task]

    def __init__(self):
        self.llm = LLM(
            model="groq/qwen/qwen3-32b",  # Modelo mais rápido e econômico
            temperature=0.7,
            max_tokens=2000
        )

    @agent
    def trending_company_finder(self) -> Agent:
        return Agent(
            config=self.agents_config['trending_company_finder'],
            tools=[ScrapeWebsiteTool()],
            llm=self.llm,  # Passar o LLM explicitamente
            memory=True
        )
    
    @agent
    def financial_researcher(self)->Agent:
        return Agent(
            config=self.agents_config['financial_researcher'],
            tools=[ScrapeWebsiteTool()],
            llm=self.llm  # Passar o LLM explicitamente
        )
    
    @agent
    def stock_picker(self)->Agent:
        return Agent(
            config=self.agents_config['stock_picker'],
            llm=self.llm,  # Passar o LLM explicitamente
            memory=True
        )
    
    @task
    def find_trending_companies(self) -> Task:
        return Task(
            config=self.tasks_config['find_trending_companies'],
            output_pydantic=TrendingCompanyList
        )
    
    @task
    def research_trending_companies(self) -> Task:
        return Task(
            config=self.tasks_config['research_trending_companies'],
            output_pydantic=TrendingCompanyResearchList
        )
    
    @task
    def pick_best_company(self) -> Task:
        return Task(
            config=self.tasks_config['pick_best_company'],
        )
    
    @crew
    def crew(self) -> Crew:
        
        long_term_memory=LongTermMemory(
            storage=LTMSQLiteStorage(
                db_path="./memory/long_term_memory_storage.db"
            )
        )
        
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.hierarchical,
            manager_llm=self.llm,
            verbose=True,
            memory=True,
            long_term_memory=long_term_memory
        )