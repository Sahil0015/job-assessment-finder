import requests
import pandas as pd
import time
import random
from bs4 import BeautifulSoup
import logging
import re

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def scrape_test_details(
    input_csv="individual_urls.csv",
    output_csv="individual_urls_detailed.csv",
    checkpoint_csv="checkpoint.csv"
):
    df = pd.read_csv(input_csv)
    
    # Load checkpoint if exists
    try:
        checkpoint_df = pd.read_csv(checkpoint_csv)
        processed_urls = set(checkpoint_df['url'].tolist())
        results = checkpoint_df.to_dict('records')
        logger.info(f"Resuming from checkpoint: {len(results)} already processed")
    except FileNotFoundError:
        processed_urls = set()
        results = []
        logger.info("Starting fresh scrape")

    session = requests.Session()
    
    # Rotate user agents
    user_agents = [
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"
    ]
    
    session.headers.update({
        "User-Agent": random.choice(user_agents),
        "Referer": "https://www.shl.com/products/product-catalog/",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
        "Accept-Encoding": "gzip, deflate, br",
        "Connection": "keep-alive"
    })

    # Initial session warmup
    try:
        session.get("https://www.shl.com/products/product-catalog/", timeout=20)
        time.sleep(random.uniform(2, 4))
    except Exception as e:
        logger.warning(f"Session warmup failed: {e}")

    def clean_text(text):
        """Clean extracted text to remove unwanted content"""
        if not text:
            return None
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove "Read more on https://..." patterns
        text = re.sub(r'Read more on https?://[^\s,]+', '', text)
        
        # Remove trailing commas and spaces
        text = re.sub(r'[,\s]+$', '', text)
        
        # Remove leading commas and spaces
        text = re.sub(r'^[,\s]+', '', text)
        
        # If empty after cleaning, return None
        return text if text else None

    def safe_text(el):
        """Safely extract and clean text from element"""
        if not el:
            return None
        return clean_text(el.get_text(strip=True))

    def extract_field_value(soup, label):
        """Extract field value with multiple fallback methods"""
        # Method 1: Find by exact string match
        tag = soup.find(string=lambda t: t and t.strip() == label)
        if tag:
            parent = tag.find_parent()
            if parent:
                # Try next sibling
                sibling = parent.find_next_sibling()
                if sibling:
                    # Get only direct text, exclude nested links/elements
                    text_parts = []
                    for content in sibling.descendants:
                        if isinstance(content, str):
                            text_parts.append(content.strip())
                    
                    result = ' '.join(text_parts)
                    return clean_text(result)
        
        # Method 2: Find by partial match (case-insensitive)
        tag = soup.find(string=re.compile(re.escape(label), re.IGNORECASE))
        if tag:
            parent = tag.find_parent()
            if parent:
                sibling = parent.find_next_sibling()
                if sibling:
                    # Remove any <a> tags to avoid "Read more" links
                    for a_tag in sibling.find_all('a'):
                        a_tag.decompose()
                    
                    return clean_text(sibling.get_text(strip=True))
        
        # Method 3: Look for dt/dd pairs (definition lists)
        dt = soup.find('dt', string=re.compile(re.escape(label), re.IGNORECASE))
        if dt:
            dd = dt.find_next_sibling('dd')
            if dd:
                # Remove links
                for a_tag in dd.find_all('a'):
                    a_tag.decompose()
                return clean_text(dd.get_text(strip=True))
        
        return None

    def fetch_with_retry(url, retries=3, base_delay=3):
        for attempt in range(retries):
            try:
                # Rotate user agent on retry
                if attempt > 0:
                    session.headers.update({
                        "User-Agent": random.choice(user_agents)
                    })
                
                r = session.get(url, timeout=25)
                r.raise_for_status()

                # Detect soft-block / empty page
                if len(r.text) < 1000:
                    logger.warning(f"Empty response for {url}")
                    raise Exception("Empty response")

                return r
                
            except requests.exceptions.HTTPError as e:
                if e.response.status_code == 429:  # Too Many Requests
                    cooldown = base_delay * (2 ** attempt) + random.uniform(5, 10)
                    logger.warning(f"Rate limited. Waiting {cooldown:.1f}s...")
                    time.sleep(cooldown)
                else:
                    logger.error(f"HTTP error {e.response.status_code}: {url}")
                    cooldown = base_delay * (2 ** attempt)
                    time.sleep(cooldown)
                    
            except Exception as e:
                cooldown = base_delay * (2 ** attempt) + random.uniform(1, 3)
                logger.warning(f"Attempt {attempt + 1} failed for {url}: {str(e)}")
                time.sleep(cooldown)
                
        return None

    # Counter for periodic saves
    save_interval = 10
    count = 0

    for idx, row in df.iterrows():
        test_name = row["test_name"]
        test_type = row["test_type"]
        url = row["url"]

        # Skip if already processed
        if url in processed_urls:
            logger.info(f"Skipping already processed: {test_name}")
            continue

        # Add longer delay every 50 requests to avoid detection
        if count > 0 and count % 50 == 0:
            cooldown = random.uniform(30, 60)
            logger.info(f"Cooldown break: {cooldown:.1f}s after {count} requests")
            time.sleep(cooldown)

        response = fetch_with_retry(url)
        if not response:
            logger.error(f"Failed after retries: {url}")
            # Save checkpoint before continuing
            pd.DataFrame(results).to_csv(checkpoint_csv, index=False)
            continue

        soup = BeautifulSoup(response.text, "html.parser")

        record = {
            "test_name": test_name, 
            "test_type": test_type
        }

        # Extract each field with improved method
        fields = ["Description", "Job levels", "Languages", "Assessment length"]
        for label in fields:
            value = extract_field_value(soup, label)
            if value:
                record[label] = value
                logger.debug(f"  {label}: {value[:50]}...")

        record["url"] = url

        # Validate record has meaningful data
        has_data = any(k in record for k in fields)
        
        if has_data:
            results.append(record)
            processed_urls.add(url)
            logger.info(f"✓ Processed ({len(results)}): {test_name}")
        else:
            logger.warning(f"⚠ No data extracted for: {test_name}")
            # Still save the record with basic info
            results.append(record)
            processed_urls.add(url)

        count += 1

        # Save checkpoint periodically
        if count % save_interval == 0:
            pd.DataFrame(results).to_csv(checkpoint_csv, index=False)
            logger.info(f"Checkpoint saved: {len(results)} records")

        # Random delay between requests
        time.sleep(random.uniform(2.0, 4.0))

    # Final save
    out_df = pd.DataFrame(results)
    out_df.to_csv(output_csv, index=False)
    logger.info(f"✓ Final output saved: {output_csv} ({len(results)} records)")

    # Clean up checkpoint
    try:
        import os
        os.remove(checkpoint_csv)
        logger.info("Checkpoint file removed")
    except:
        pass

    return out_df


if __name__ == "__main__":
    scrape_test_details()