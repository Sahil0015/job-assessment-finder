import pandas as pd
from typing import List
from langchain.schema import Document
from config import ASSESSMENT_TYPES


class DataLoader:
    """Handles loading and processing of CSV data"""

    @staticmethod
    def load_assessments(csv_path: str) -> pd.DataFrame:
        """Load assessment catalog from CSV"""
        df = pd.read_csv(csv_path)

        required_cols = [
            "test_name",
            "test_type",
            "Description",
            "url",
        ]

        missing = set(required_cols) - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns in assessments CSV: {missing}")

        return df

    @staticmethod
    def load_train_data(csv_path: str) -> pd.DataFrame:
        """
        Load training data (long format)

        Expected columns:
            Query | Assessment_url
        """
        df = pd.read_csv(csv_path)
        
        # Group URLs per query
        df_grouped = df.groupby("Query")["Assessment_url"].apply(lambda x: list(x.dropna())).reset_index()
        df_grouped.columns = ["query", "urls"]
        df_grouped = df_grouped[df_grouped["urls"].str.len() > 0]
        
        return df_grouped

    @staticmethod
    def load_test_data(csv_path: str) -> pd.DataFrame:
        """
        Load test queries only

        Expected column:
            Query
        """
        df = pd.read_csv(csv_path)
        df = df.rename(columns={"Query": "query"})
        
        # Remove empty and duplicate queries
        df = df.dropna(subset=["query"])
        df = df[df["query"].astype(str).str.strip() != ""]
        df = df.drop_duplicates(subset=["query"]).reset_index(drop=True)
        
        return df

    @staticmethod
    def prepare_documents(df: pd.DataFrame) -> List[Document]:
        """Convert assessment DataFrame to LangChain documents with ENRICHED content for better retrieval"""
        documents = []

        for idx, row in df.iterrows():
            # Expand test_type codes to full names
            test_types = [ASSESSMENT_TYPES.get(code, code) 
                            for code in row['test_type'] if code in ASSESSMENT_TYPES]
            
            # Extract test name parts for better keyword matching
            test_name = str(row['test_name'])
            description = str(row['Description'])
            
            # ENRICHED content: include test name multiple times and all relevant info
            # This helps both BM25 (keyword) and semantic search
            content = f"""
{test_name}

{description}

Assessment Type: {', '.join(test_types)}

Test Name: {test_name}
Test Category: {row['test_type']}
Types: {', '.join(test_types)}
            """.strip()
            
            # Keep only essential metadata for retrieval
            metadata = {
                'url': row['url'],
                'test_name': test_name
            }
            
            documents.append(Document(page_content=content, metadata=metadata))

        return documents

        return documents


    @staticmethod
    def extract_expected_urls(row: pd.Series) -> List[str]:
        """Extract expected URLs from a training row"""
        return [
            str(url).strip()
            for url in row["urls"]
            if pd.notna(url) and str(url).strip()
        ]
