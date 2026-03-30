"""
NPCI UPI Daily Statistics Downloader
Downloads daily UPI statistics from May 2021 to January 2026
and merges them into a single CSV file in descending order.
"""

import os
import time
import glob
import pandas as pd
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.action_chains import ActionChains
from webdriver_manager.chrome import ChromeDriverManager
from datetime import datetime


class NPCIDailyDownloader:
    def __init__(self, download_dir=None):
        """Initialize the downloader with download directory."""
        if download_dir is None:
            self.download_dir = os.path.join(os.path.dirname(__file__), "raw_data")
        else:
            self.download_dir = download_dir
        
        # Create download directory if it doesn't exist
        os.makedirs(self.download_dir, exist_ok=True)
        
        # Setup Chrome options
        self.chrome_options = Options()
        self.chrome_options.add_experimental_option("prefs", {
            "download.default_directory": self.download_dir,
            "download.prompt_for_download": False,
            "download.directory_upgrade": True,
            "safebrowsing.enabled": True
        })
        self.chrome_options.add_argument("--disable-gpu")
        self.chrome_options.add_argument("--no-sandbox")
        self.chrome_options.add_argument("--disable-dev-shm-usage")
        self.chrome_options.add_argument("--window-size=1920,1080")
        
        self.driver = None
        self.wait = None
        self.downloaded_files = []
    
    def start_browser(self):
        """Start the Chrome browser."""
        print("Starting Chrome browser...")
        service = Service(ChromeDriverManager().install())
        self.driver = webdriver.Chrome(service=service, options=self.chrome_options)
        self.wait = WebDriverWait(self.driver, 30)
        print("Browser started successfully!")
    
    def close_browser(self):
        """Close the browser."""
        if self.driver:
            self.driver.quit()
            print("Browser closed.")
    
    def navigate_to_page(self):
        """Navigate to the NPCI UPI statistics page."""
        url = "https://www.npci.org.in/product/upi/product-statistics"
        print(f"Navigating to {url}...")
        self.driver.get(url)
        time.sleep(5)  # Wait for initial page load
    
    def click_daily_statistics(self):
        """Click on the Daily Statistics tab (should be default)."""
        print("Ensuring Daily Statistics tab is selected...")
        try:
            # Try different selectors for Daily Statistics tab
            selectors = [
                "//a[contains(text(), 'Daily Statistics')]",
                "//button[contains(text(), 'Daily Statistics')]",
                "//span[contains(text(), 'Daily Statistics')]",
                "//*[contains(@class, 'tab') and contains(text(), 'Daily')]",
                "//li[contains(text(), 'Daily')]",
                "//div[contains(text(), 'Daily Statistics')]",
            ]
            
            for selector in selectors:
                try:
                    daily_tab = self.driver.find_element(By.XPATH, selector)
                    daily_tab.click()
                    print("Clicked Daily Statistics tab!")
                    time.sleep(2)
                    return True
                except:
                    continue
            
            print("Daily Statistics tab might already be selected (default).")
            return True
        except Exception as e:
            print(f"Note: {e}")
            return True
    
    def get_current_files_in_download_dir(self):
        """Get list of current files in download directory."""
        return set(glob.glob(os.path.join(self.download_dir, "*.*")))
    
    def select_month_and_year(self, month, year):
        """Select month and year from dropdowns."""
        print(f"Selecting {month} {year}...")
        
        try:
            time.sleep(1)
            
            # Find all dropdown elements - typically they have specific classes
            # The website shows "January" and "2026" dropdowns
            
            # First, let's find the month dropdown and click it
            # Try to find dropdown by looking for the current month text
            month_names = ["January", "February", "March", "April", "May", "June",
                          "July", "August", "September", "October", "November", "December"]
            
            # Find clickable element containing a month name
            month_dropdown = None
            for m in month_names:
                try:
                    elements = self.driver.find_elements(By.XPATH, f"//span[text()='{m}'] | //div[text()='{m}']")
                    for el in elements:
                        parent = el.find_element(By.XPATH, "./..")
                        if "dropdown" in parent.get_attribute("class").lower() or "select" in parent.get_attribute("class").lower():
                            month_dropdown = el
                            break
                        # Check grandparent
                        grandparent = parent.find_element(By.XPATH, "./..")
                        if "dropdown" in grandparent.get_attribute("class").lower():
                            month_dropdown = el
                            break
                    if month_dropdown:
                        break
                except:
                    continue
            
            if month_dropdown:
                month_dropdown.click()
                time.sleep(0.5)
                
                # Select the target month from dropdown options
                month_option = self.wait.until(
                    EC.element_to_be_clickable((By.XPATH, 
                        f"//li[normalize-space()='{month}'] | //div[contains(@class,'option') and text()='{month}'] | //span[text()='{month}']"))
                )
                month_option.click()
                time.sleep(0.5)
            else:
                # Alternative: find dropdowns by position
                dropdowns = self.driver.find_elements(By.XPATH, "//div[contains(@class, 'dropdown')] | //div[contains(@class, 'select')]")
                if len(dropdowns) >= 1:
                    dropdowns[0].click()
                    time.sleep(0.5)
                    month_option = self.wait.until(
                        EC.element_to_be_clickable((By.XPATH, f"//li[text()='{month}'] | //*[text()='{month}']"))
                    )
                    month_option.click()
                    time.sleep(0.5)
            
            # Now find and click the year dropdown
            year_str = str(year)
            year_dropdown = None
            for y in ["2021", "2022", "2023", "2024", "2025", "2026"]:
                try:
                    elements = self.driver.find_elements(By.XPATH, f"//span[text()='{y}'] | //div[text()='{y}']")
                    for el in elements:
                        parent = el.find_element(By.XPATH, "./..")
                        if "dropdown" in parent.get_attribute("class").lower() or "select" in parent.get_attribute("class").lower():
                            year_dropdown = el
                            break
                        grandparent = parent.find_element(By.XPATH, "./..")
                        if "dropdown" in grandparent.get_attribute("class").lower():
                            year_dropdown = el
                            break
                    if year_dropdown:
                        break
                except:
                    continue
            
            if year_dropdown:
                year_dropdown.click()
                time.sleep(0.5)
                
                year_option = self.wait.until(
                    EC.element_to_be_clickable((By.XPATH, 
                        f"//li[normalize-space()='{year_str}'] | //div[contains(@class,'option') and text()='{year_str}'] | //span[text()='{year_str}']"))
                )
                year_option.click()
                time.sleep(0.5)
            else:
                # Alternative approach
                dropdowns = self.driver.find_elements(By.XPATH, "//div[contains(@class, 'dropdown')] | //div[contains(@class, 'select')]")
                if len(dropdowns) >= 2:
                    dropdowns[1].click()
                    time.sleep(0.5)
                    year_option = self.wait.until(
                        EC.element_to_be_clickable((By.XPATH, f"//li[text()='{year_str}'] | //*[text()='{year_str}']"))
                    )
                    year_option.click()
                    time.sleep(0.5)
            
            print(f"Selected {month} {year}!")
            time.sleep(1)  # Wait for data to load
            return True
            
        except Exception as e:
            print(f"Error selecting {month} {year}: {e}")
            return False
    
    def click_download(self):
        """Click the download button."""
        print("Clicking download button...")
        try:
            # Various selectors for download button
            download_selectors = [
                "//span[contains(text(), 'Download')]/..",
                "//button[contains(text(), 'Download')]",
                "//a[contains(text(), 'Download')]",
                "//*[contains(@class, 'download')]",
                "//span[contains(text(), 'Download')]",
                "//div[contains(text(), 'Download')]",
                "//*[contains(@aria-label, 'download')]",
                "//img[contains(@src, 'download') or contains(@alt, 'download')]/..",
            ]
            
            for selector in download_selectors:
                try:
                    download_btn = self.driver.find_element(By.XPATH, selector)
                    if download_btn.is_displayed() and download_btn.is_enabled():
                        download_btn.click()
                        print("Download initiated!")
                        return True
                except:
                    continue
            
            # Try clicking by JavaScript
            try:
                download_elements = self.driver.find_elements(By.XPATH, "//*[contains(text(), 'Download')]")
                for el in download_elements:
                    if el.is_displayed():
                        self.driver.execute_script("arguments[0].click();", el)
                        print("Download initiated via JavaScript!")
                        return True
            except:
                pass
            
            print("Could not find download button!")
            return False
            
        except Exception as e:
            print(f"Error clicking download: {e}")
            return False
    
    def wait_for_download(self, old_files, timeout=30):
        """Wait for download to complete and return new file."""
        print("Waiting for download to complete...")
        seconds = 0
        while seconds < timeout:
            time.sleep(1)
            
            # Check for partial downloads
            crdownload_files = glob.glob(os.path.join(self.download_dir, "*.crdownload"))
            tmp_files = glob.glob(os.path.join(self.download_dir, "*.tmp"))
            
            if not crdownload_files and not tmp_files:
                # Check if new files were added
                current_files = self.get_current_files_in_download_dir()
                new_files = current_files - old_files
                if new_files:
                    print("Download completed!")
                    return list(new_files)[0]
            
            seconds += 1
        
        print("Download timeout!")
        return None
    
    def rename_file(self, file_path, month, year):
        """Rename the downloaded file to include month and year."""
        if not file_path or not os.path.exists(file_path):
            return None
        
        ext = os.path.splitext(file_path)[1]
        new_name = os.path.join(self.download_dir, f"upi_daily_{year}_{month}{ext}")
        
        # If file already exists with same name, add a suffix
        counter = 1
        base_new_name = new_name
        while os.path.exists(new_name) and new_name != file_path:
            name_without_ext = os.path.splitext(base_new_name)[0]
            new_name = f"{name_without_ext}_{counter}{ext}"
            counter += 1
        
        if file_path != new_name:
            os.rename(file_path, new_name)
        
        print(f"File saved as: {os.path.basename(new_name)}")
        return new_name
    
    def get_months_to_download(self):
        """Generate list of months from May 2021 to January 2026."""
        months = [
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December"
        ]
        
        month_year_list = []
        
        # Start from May 2021
        start_year = 2021
        start_month_idx = 4  # May (0-indexed)
        
        # End at January 2026
        end_year = 2026
        end_month_idx = 0  # January (0-indexed)
        
        for year in range(start_year, end_year + 1):
            for month_idx in range(12):
                # Skip months before May 2021
                if year == start_year and month_idx < start_month_idx:
                    continue
                # Skip months after January 2026
                if year == end_year and month_idx > end_month_idx:
                    break
                
                month_year_list.append((months[month_idx], year))
        
        return month_year_list
    
    def download_all(self):
        """Download all daily statistics from May 2021 to January 2026."""
        try:
            self.start_browser()
            self.navigate_to_page()
            self.click_daily_statistics()
            
            months_to_download = self.get_months_to_download()
            print(f"\nTotal months to download: {len(months_to_download)}")
            print("=" * 50)
            
            for i, (month, year) in enumerate(months_to_download, 1):
                print(f"\n[{i}/{len(months_to_download)}] Processing {month} {year}...")
                
                try:
                    # Get current files before download
                    old_files = self.get_current_files_in_download_dir()
                    
                    if self.select_month_and_year(month, year):
                        time.sleep(2)  # Wait for data to load
                        
                        if self.click_download():
                            new_file = self.wait_for_download(old_files)
                            if new_file:
                                renamed_file = self.rename_file(new_file, month, year)
                                if renamed_file:
                                    self.downloaded_files.append(renamed_file)
                        else:
                            print(f"Failed to click download for {month} {year}")
                    else:
                        print(f"Failed to select {month} {year}")
                        
                except Exception as e:
                    print(f"Error processing {month} {year}: {e}")
                    continue
                
                time.sleep(1)  # Small delay between downloads
            
            print("\n" + "=" * 50)
            print(f"Downloaded {len(self.downloaded_files)} files!")
            return self.downloaded_files
            
        finally:
            self.close_browser()
    
    def merge_files(self, output_file="upi_daily_merged.csv"):
        """Merge all downloaded files into one CSV, sorted in descending order."""
        print("\nMerging downloaded files...")
        
        # Find all CSV and Excel files
        csv_files = glob.glob(os.path.join(self.download_dir, "upi_daily_*.csv"))
        xlsx_files = glob.glob(os.path.join(self.download_dir, "upi_daily_*.xlsx"))
        xls_files = glob.glob(os.path.join(self.download_dir, "upi_daily_*.xls"))
        
        all_files = csv_files + xlsx_files + xls_files
        
        if not all_files:
            print("No files found to merge!")
            return None
        
        print(f"Found {len(all_files)} files to merge...")
        
        all_data = []
        month_to_num = {
            'January': 1, 'February': 2, 'March': 3, 'April': 4,
            'May': 5, 'June': 6, 'July': 7, 'August': 8,
            'September': 9, 'October': 10, 'November': 11, 'December': 12
        }
        
        for file_path in all_files:
            try:
                # Extract month and year from filename
                filename = os.path.basename(file_path)
                parts = filename.replace("upi_daily_", "").split("_")
                
                year = parts[0] if len(parts) >= 1 else "Unknown"
                month = parts[1].replace(".csv", "").replace(".xlsx", "").replace(".xls", "") if len(parts) >= 2 else "Unknown"
                
                # Read the file
                if file_path.endswith('.csv'):
                    df = pd.read_csv(file_path)
                else:
                    df = pd.read_excel(file_path)
                
                # Add source info columns
                if 'Source_Year' not in df.columns:
                    df['Source_Year'] = year
                if 'Source_Month' not in df.columns:
                    df['Source_Month'] = month
                
                all_data.append(df)
                print(f"  Loaded: {filename} ({len(df)} rows)")
                
            except Exception as e:
                print(f"  Error reading {file_path}: {e}")
        
        if not all_data:
            print("No data could be loaded!")
            return None
        
        # Concatenate all dataframes
        merged_df = pd.concat(all_data, ignore_index=True)
        
        # Try to sort by date (descending)
        try:
            # Try to find and parse date column
            date_columns = ['Day', 'Date', 'date', 'day', 'DATE', 'DAY']
            date_col = None
            for col in date_columns:
                if col in merged_df.columns:
                    date_col = col
                    break
            
            if date_col:
                # Parse dates and sort
                merged_df['_sort_date'] = pd.to_datetime(merged_df[date_col], errors='coerce')
                merged_df = merged_df.sort_values(by='_sort_date', ascending=False)
                merged_df = merged_df.drop(columns=['_sort_date'])
            else:
                # Sort by year and month
                if 'Source_Year' in merged_df.columns and 'Source_Month' in merged_df.columns:
                    merged_df['_year_num'] = pd.to_numeric(merged_df['Source_Year'], errors='coerce')
                    merged_df['_month_num'] = merged_df['Source_Month'].map(month_to_num)
                    merged_df = merged_df.sort_values(
                        by=['_year_num', '_month_num'],
                        ascending=[False, False]
                    )
                    merged_df = merged_df.drop(columns=['_year_num', '_month_num'])
                    
        except Exception as e:
            print(f"Warning: Could not sort data: {e}")
        
        # Save merged file
        output_path = os.path.join(self.download_dir, output_file)
        merged_df.to_csv(output_path, index=False)
        
        print(f"\n{'='*50}")
        print(f"Merged data saved to: {output_path}")
        print(f"Total rows: {len(merged_df)}")
        print(f"{'='*50}")
        
        return output_path


def main():
    """Main function to run the downloader."""
    print("=" * 60)
    print("NPCI UPI Daily Statistics Downloader")
    print("Downloading data from May 2021 to January 2026")
    print("=" * 60)
    
    # Set download directory to ATSA_Project folder
    script_dir = os.path.dirname(os.path.abspath(__file__))
    download_dir = os.path.join(script_dir, "downloads")
    
    # Initialize downloader
    downloader = NPCIDailyDownloader(download_dir=download_dir)
    
    # Download all files
    downloaded_files = downloader.download_all()
    
    # Merge all files into one CSV
    if downloaded_files:
        merged_file = downloader.merge_files()
        if merged_file:
            print("\n" + "=" * 60)
            print("SUCCESS! All data merged into:", merged_file)
            print("=" * 60)
    else:
        print("\nNo files were downloaded. Please check the website manually.")


if __name__ == "__main__":
    main()
