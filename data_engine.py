import time
import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import requests
import xml.etree.ElementTree as ET
from nsepython import nse_eq
from nselib import capital_market
from bs4 import BeautifulSoup
import database as db
# --- 1. NEW HELPER FUNCTION (Paste this above your main function) ---
# --- HELPER: SCREENER FETCH (DEBUG VERSION) ---
def fetch_from_screener(ticker):
    """
    Fetches backup data from Screener.in with DEBUG prints.
    """
    try:
        # Clean ticker (ZOMATO.NS -> ZOMATO)
        clean_ticker = ticker.upper().replace(".NS", "").replace(".BO", "")
        url = f"https://www.screener.in/company/{clean_ticker}/consolidated/"
        
        print(f"🕵️ CHECKING SCREENER: {url}") # Debug Print
        
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/110.0.0.0 Safari/537.36"
        }
        
        response = requests.get(url, headers=headers, timeout=5)
        
        if response.status_code != 200:
            # Try non-consolidated if consolidated fails
            url = f"https://www.screener.in/company/{clean_ticker}/"
            print(f"🔄 Retrying non-consolidated: {url}")
            response = requests.get(url, headers=headers, timeout=5)
            if response.status_code != 200:
                print("❌ Screener: 404 Not Found")
                return None
            
        soup = BeautifulSoup(response.text, "html.parser")

        data = {}

        # Sector: Screener links the company's classification as /market/... with a title
        # ("Broad Industry", "Industry", sometimes "Sector"/"Broad Sector"). Prefer the broadest.
        classification = {a.get("title"): a.get_text(strip=True)
                          for a in soup.select('a[href^="/market/"]') if a.get("title")}
        for key in ("Broad Sector", "Sector", "Broad Industry", "Industry"):
            if classification.get(key):
                data['sector'] = classification[key]
                break

        # Look specifically for the Top Ratios list
        ratios_ul = soup.find("ul", {"id": "top-ratios"})
        
        if not ratios_ul:
            print("❌ Screener: Could not find 'top-ratios' section on page.")
            return data or None

        # Loop through list items
        for li in ratios_ul.find_all("li"):
            name_tag = li.find("span", class_="name")
            val_tag = li.find("span", class_="number")
            
            if name_tag and val_tag:
                name = name_tag.text.strip()
                val_text = val_tag.text.strip().replace(",", "")
                
                try:
                    val = float(val_text)
                    
                    if "Market Cap" in name:
                        data['marketCap'] = val * 10000000  # Convert Cr
                    elif "Stock P/E" in name:
                        data['trailingPE'] = val
                    elif "Dividend Yield" in name:
                        data['dividendYield'] = val  # Keep as % (e.g. 1.5)
                    elif "Current Price" in name:
                        data['currentPrice'] = val
                except ValueError:
                    continue

        if data:
            print(f"✅ Screener Success for {clean_ticker}: Found {len(data)} items")
            return data
        else:
            print("⚠️ Screener: Page found, but no data extracted.")
            return None
        
    except Exception as e:
        print(f"⚠️ Screener Error: {e}")
        return None
# --- UTILITY FUNCTIONS ---
def search_tickers(query):
    url = f"https://query2.finance.yahoo.com/v1/finance/search?q={query}&quotesCount=10&newsCount=0"
    headers = {'User-Agent': 'Mozilla/5.0'}
    try:
        response = requests.get(url, headers=headers)
        data = response.json()
        search_results = {}
        if 'quotes' in data:
            for quote in data['quotes']:
                symbol = quote.get('symbol', '')
                if symbol.endswith('.NS') or symbol.endswith('.BO'):
                    shortname = quote.get('shortname', symbol)
                    label = f"{symbol} - {shortname}"
                    search_results[label] = symbol
        return search_results
    except:
        return {}
def get_nse_fundamentals(ticker):
    try:
        # --- YOUR EXISTING CODE STARTS HERE ---
        # 1. SUFFIX FIX 
        ticker = ticker.strip()
        
        if ticker.isdigit():
            yf_ticker_name = f"{ticker}.BO"
            symbol = ticker 
        elif not ticker.endswith(".NS") and not ticker.endswith(".BO"):
            yf_ticker_name = f"{ticker}.NS"
            symbol = ticker
        else:
            yf_ticker_name = ticker
            symbol = ticker.replace(".NS", "").replace(".BO", "")

        base_data = {
            "sector": "N/A",
            "marketCap": 0,
            "trailingPE": "N/A",
            "dividendYield": 0.0,
            "currentPrice": 0.0
        }

        # 2. FETCH FROM YFINANCE
        yf_obj = yf.Ticker(yf_ticker_name)
        
        # Market Cap
        try:
            mcap = yf_obj.fast_info.market_cap
            if mcap:
                base_data['marketCap'] = mcap
        except:
            pass

        # Fundamentals
        try:
            info = yf_obj.info
            price = info.get("currentPrice") or info.get("regularMarketPrice") or 0
            base_data['currentPrice'] = price
            base_data['sector'] = info.get("sector", "N/A")

            pe = info.get("trailingPE")
            if pe is None:
                pe = info.get("forwardPE")
            if pe is not None:
                base_data['trailingPE'] = pe
            
            # dividendYield is always stored as a percent (0.47 means 0.47%).
            # Yahoo's "dividendYield" is already a percent; "trailingAnnualDividendYield"
            # is a fraction (0.0047), so it is scaled up.
            dy = info.get("dividendYield")
            if dy is None and info.get("trailingAnnualDividendYield") is not None:
                dy = info["trailingAnnualDividendYield"] * 100
            if dy is not None:
                base_data['dividendYield'] = float(dy)

        except Exception as e:
            # Yahoo often rate-limits / blocks cloud servers (e.g. Streamlit Cloud)
            print(f"YF Data Error: {e}")

        # --- 3. SCREENER.IN BACKUP ---
        # Fills whatever Yahoo could not provide (common on cloud hosts and for new listings)
        if (base_data['sector'] in (None, "", "N/A") or
            base_data['trailingPE'] == "N/A" or
            base_data['marketCap'] == 0 or
            base_data['dividendYield'] == 0.0):

            screener_data = fetch_from_screener(symbol)

            if screener_data:
                if screener_data.get('sector') and base_data['sector'] in (None, "", "N/A"):
                    base_data['sector'] = screener_data['sector']

                # Update Market Cap only if Yahoo missed it
                if screener_data.get('marketCap') and base_data['marketCap'] == 0: 
                    base_data['marketCap'] = screener_data['marketCap']
                
                # Update PE only if Yahoo missed it
                if screener_data.get('trailingPE') and base_data['trailingPE'] == "N/A": 
                    base_data['trailingPE'] = screener_data['trailingPE']
                
                # Update Dividend only if Yahoo missed it. Screener shows a percent
                # (e.g. 0.47), the same unit as base_data, so no conversion.
                if screener_data.get('dividendYield') and base_data['dividendYield'] == 0.0:
                    base_data['dividendYield'] = screener_data['dividendYield']
                
                # Update Price only if Yahoo missed it
                if screener_data.get('currentPrice') and base_data['currentPrice'] == 0: 
                    base_data['currentPrice'] = screener_data['currentPrice']

        return base_data

    except Exception as e:
        return {"sector": "N/A", "marketCap": 0, "trailingPE": "N/A", "dividendYield": 0.0}


# --- FUNDAMENTALS CACHE ---
# Complete results are kept for a day. Incomplete ones (a data source was blocked or
# timed out) only for a few minutes, so a temporary failure doesn't stick for 24 hours.
FUNDAMENTALS_TTL_COMPLETE = 24 * 60 * 60
FUNDAMENTALS_TTL_INCOMPLETE = 10 * 60


def _fundamentals_complete(data):
    # Dividend yield is not checked: 0% is a real value for companies that pay none.
    return (data.get("sector") not in (None, "", "N/A")
            and data.get("trailingPE") not in (None, "", "N/A")
            and bool(data.get("marketCap")))


@st.cache_resource
def _fundamentals_store():
    """Process-wide {ticker: (expires_at, data)}, shared by all sessions; cleared on reboot."""
    return {}


def get_fundamentals_cached(ticker, now=None):
    now = time.time() if now is None else now
    store = _fundamentals_store()
    hit = store.get(ticker)
    if hit and hit[0] > now:
        return dict(hit[1])
    data = get_nse_fundamentals(ticker)
    ttl = FUNDAMENTALS_TTL_COMPLETE if _fundamentals_complete(data) else FUNDAMENTALS_TTL_INCOMPLETE
    store[ticker] = (now + ttl, data)
    return dict(data)
