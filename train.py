"""Training and evaluation script"""
from pipeline import AssessmentRAGPipeline
from data_loader import DataLoader
from config import ASSESSMENTS_CSV, TRAIN_CSV
import re
from datetime import datetime

# CONFIGURATION
NUM_QUERIES = None  # Number of queries to test (set to None for all queries)


def normalize_url(url: str) -> str:
    """Normalize URL for comparison - handles both URL formats"""
    if not url:
        return url
    
    url = url.strip()
    url = url.split('?')[0].split('#')[0]  # Remove query params
    url = url.replace('/solutions/products/', '/products/')  # Normalize: remove /solutions/
    url = url.rstrip('/')  # Remove trailing slash
    url = re.sub(r'(?<!:)//+', '/', url)  # Remove double slashes
    return url.lower()


def main():
    print("="*80)
    print("RAG PIPELINE EVALUATION")
    print("="*80)
    
    # Initialize pipeline
    pipeline = AssessmentRAGPipeline(ASSESSMENTS_CSV)
    
    # Load train data
    data_loader = DataLoader()
    train_df = data_loader.load_train_data(TRAIN_CSV)
    
    # Limit queries if specified
    test_df = train_df.head(NUM_QUERIES) if NUM_QUERIES else train_df
    total_queries = len(test_df)
    
    total_matches = 0
    total_actual = 0
    
    # Open output file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"evaluation_results_{timestamp}.txt"
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("="*100 + "\n")
        f.write("RAG PIPELINE EVALUATION RESULTS\n")
        f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Queries tested: {total_queries}\n")
        f.write("="*100 + "\n\n")
        
        for idx, row in test_df.iterrows():
            query = row['query']
            actual_urls = [normalize_url(url) for url in data_loader.extract_expected_urls(row)]
            
            print(f"\n{'='*100}")
            print(f"Query {idx+1}/{total_queries}")
            print(f"{'='*100}")
            print(f"Raw Query: {query}")
            
            # Write to file
            f.write(f"\n{'='*100}\n")
            f.write(f"Query {idx+1}/{total_queries}\n")
            f.write(f"{'='*100}\n")
            f.write(f"Raw Query: {query}\n\n")
            
            # Get predictions using parallel retrieval (returns URLs directly)
            predicted_urls = [normalize_url(url) for url in pipeline.recommend(query)]
            
            # Calculate metrics
            predicted_set = set(predicted_urls)
            actual_set = set(actual_urls)
            matches = predicted_set & actual_set
            match_count = len(matches)
            
            total_matches += match_count
            total_actual += len(actual_urls)
            
            recall = match_count / len(actual_urls) * 100 if actual_urls else 0
            
            # Console output
            print(f"\n📊 Recall@{len(predicted_urls)}: {match_count}/{len(actual_urls)} ({recall:.1f}%)\n")
            
            # File output
            f.write(f"Recall@{len(predicted_urls)}: {match_count}/{len(actual_urls)} ({recall:.1f}%)\n\n")
            
            # Side-by-side comparison
            print(f"{'PREDICTED URLs':<60} | {'ACTUAL URLs':<60}")
            print("-"*123)
            f.write(f"{'PREDICTED URLs':<60} | {'ACTUAL URLs':<60}\n")
            f.write("-"*123 + "\n")
            
            max_rows = max(len(predicted_urls), len(actual_urls))
            for i in range(max_rows):
                pred = predicted_urls[i] if i < len(predicted_urls) else ""
                act = actual_urls[i] if i < len(actual_urls) else ""
                
                # Determine status
                pred_status = "✅" if pred and pred in actual_set else ("❌" if pred else "  ")
                act_status = "✅" if act and act in predicted_set else ("❌" if act else "  ")
                
                # Truncate for display
                pred_short = (pred[:55] + "...") if len(pred) > 58 else pred
                act_short = (act[:55] + "...") if len(act) > 58 else act
                
                # Console output
                pred_display = f"{pred_status} {pred_short}" if pred else ""
                act_display = f"{act_status} {act_short}" if act else ""
                print(f"{pred_display:<60} | {act_display:<60}")
                
                # File output (full URLs)
                pred_file = f"{pred_status} {pred}" if pred else ""
                act_file = f"{act_status} {act}" if act else ""
                f.write(f"{pred_file:<60} | {act_file}\n")
            
            print("-"*123)
            f.write("-"*123 + "\n")
            
            # Detailed breakdown
            if matches:
                print(f"\n✅ Matched ({match_count}):")
                f.write(f"\n✅ Matched ({match_count}):\n")
                for url in sorted(matches):
                    print(f"   {url}")
                    f.write(f"   {url}\n")
            
            missed = actual_set - predicted_set
            if missed:
                print(f"\n❌ Missed ({len(missed)}):")
                f.write(f"\n❌ Missed ({len(missed)}):\n")
                for url in sorted(missed):
                    print(f"   {url}")
                    f.write(f"   {url}\n")
            
            extra = predicted_set - actual_set
            if extra:
                print(f"\n⚠️  Extra ({len(extra)}):")
                f.write(f"\n⚠️  Extra ({len(extra)}):\n")
                for url in sorted(extra):
                    print(f"   {url}")
                    f.write(f"   {url}\n")
            
            f.write("\n")
        
        # Overall statistics
        overall_recall = total_matches / total_actual * 100 if total_actual else 0
        
        print(f"\n{'='*100}")
        print(f"OVERALL RESULTS")
        print(f"{'='*100}")
        print(f"Queries: {total_queries}")
        print(f"Matches: {total_matches}/{total_actual}")
        print(f"Recall: {overall_recall:.2f}%")
        print(f"{'='*100}\n")
        
        f.write(f"\n{'='*100}\n")
        f.write(f"OVERALL RESULTS\n")
        f.write(f"{'='*100}\n")
        f.write(f"Queries: {total_queries}\n")
        f.write(f"Matches: {total_matches}/{total_actual}\n")
        f.write(f"Recall: {overall_recall:.2f}%\n")
        f.write(f"{'='*100}\n")
    
    print(f"\n💾 Results saved to: {output_file}\n")


if __name__ == "__main__":
    main()
