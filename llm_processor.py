from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from typing import Dict
from config import GROQ_API_KEY, GROQ_MODEL


class LLMProcessor:
    """LLM processor for query enhancement and aspect extraction"""
    
    def __init__(self):
        """Initialize LLM"""
        self.llm = ChatGroq(
            groq_api_key=GROQ_API_KEY,
            model_name=GROQ_MODEL,
            temperature=0.1
        )
    
    def enhance_query(self, raw_query: str) -> str:
        """Remove irrelevant information and enhance the query
        
        Args:
            raw_query: Original job query
            
        Returns:
            Enhanced query with irrelevant info removed
        """
        prompt = PromptTemplate(
            input_variables=["query"],
            template="""Clean this job query by removing irrelevant information while preserving all important details.

Original Query: {query}

Remove:
- Generic greetings, pleasantries, filler words
- Redundant phrases
- Unnecessary context that doesn't relate to skills, role, or requirements

Keep and preserve:
- Job title, role name
- All technical skills, tools, technologies
- All soft skills, competencies
- Experience level, seniority
- Any specific requirements or qualifications

Output a concise, focused query (1-3 sentences) with only the essential information.

Enhanced Query:"""
        )
        
        try:
            chain = prompt | self.llm | StrOutputParser()
            enhanced = chain.invoke({"query": raw_query})
            enhanced_query = enhanced.strip()
            
            print(f"  Original: {raw_query[:100]}...")
            print(f"  Enhanced: {enhanced_query[:100]}...")
            
            return enhanced_query
            
        except Exception as e:
            print(f"⚠️  Query enhancement failed: {e}, using original query")
            return raw_query
    
    def extract_query_aspects(self, enhanced_query: str) -> Dict[str, str]:
        """Extract technical skills, soft skills, and role/seniority from query
        
        Args:
            enhanced_query: Cleaned/enhanced job query
            
        Returns:
            Dict with 'technical', 'soft', and 'role' keys
        """
        prompt = PromptTemplate(
            input_variables=["query"],
            template="""Extract three aspects from this job query for assessment search:

Job Query: {query}

Extract and output in this exact format:
TECHNICAL: [List technical skills, programming languages, tools, technical knowledge]
SOFT: [List soft skills, personality traits, behavioral competencies, interpersonal skills]
ROLE: [Job title, seniority level, position type]

Be specific and concise. Use comma-separated lists.

Output:"""
        )
        
        try:
            chain = prompt | self.llm | StrOutputParser()
            response = chain.invoke({"query": enhanced_query})
            
            # Parse response
            aspects = {
                'technical': '',
                'soft': '',
                'role': ''
            }
            
            for line in response.strip().split('\n'):
                line = line.strip()
                if line.startswith('TECHNICAL:'):
                    aspects['technical'] = line.replace('TECHNICAL:', '').strip()
                elif line.startswith('SOFT:'):
                    aspects['soft'] = line.replace('SOFT:', '').strip()
                elif line.startswith('ROLE:'):
                    aspects['role'] = line.replace('ROLE:', '').strip()
            
            print(f"  Technical: {aspects['technical'][:80]}...")
            print(f"  Soft Skills: {aspects['soft'][:80]}...")
            print(f"  Role: {aspects['role'][:80]}...")
            
            return aspects
            
        except Exception as e:
            print(f"⚠️  Aspect extraction failed: {e}, using enhanced query for all aspects")
            return {
                'technical': enhanced_query,
                'soft': enhanced_query,
                'role': enhanced_query
            }
