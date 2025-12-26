import requests
from bs4 import BeautifulSoup
import pandas as pd
from urllib.parse import urljoin

BASE_URL = "https://www.shl.com"
BASE_CATALOG_URL = "https://www.shl.com/products/product-catalog/"

headers = {
    "User-Agent": "Mozilla/5.0"
}

def scrape_individual_test_solutions(
    output_csv="individual_urls.csv",
    start_range=range(0, 373, 12)
):
    all_data = []

    for start in start_range:
        params = {
            "start": start,
            "type": 1
        }

        response = requests.get(BASE_CATALOG_URL, headers=headers, params=params)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")
        tables = soup.find_all("table")

        if not tables:
            print(f"No tables found at start={start}")
            continue

        # Conditional table selection
        if start == 0:
            if len(tables) < 2:
                print(f"Second table missing at start={start}")
                continue
            table = tables[1]
        else:
            table = tables[0]

        rows = table.find_all("tr")

        for row in rows[1:]:
            cols = row.find_all("td")
            if len(cols) < 4:
                continue

            # Test name + URL
            link = cols[0].find("a")
            if not link:
                continue

            test_name = link.get_text(strip=True)
            test_url = urljoin(BASE_URL, link.get("href"))

            # ✅ Test Type (A / P / K)
            test_type = cols[3].get_text(strip=True)

            all_data.append({
                "test_name": test_name,
                "test_type": test_type,
                "url": test_url
            })

        print(f"Processed start={start}")

    df = pd.DataFrame(all_data).drop_duplicates()
    df.to_csv(output_csv, index=False)

    print(f"Saved {output_csv}")
    return df


if __name__ == "__main__":
    scrape_individual_test_solutions()
