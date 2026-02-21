import unittest
from unittest.mock import patch, MagicMock
import pandas as pd
import numpy as np
import script

class TestTimmerStats(unittest.TestCase):

    def setUp(self):
        # Mocking basic data for technical analysis
        self.tickers = script.M7_TICKERS
        dates = pd.date_range(start='2025-01-01', periods=100)
        self.mock_prices = pd.DataFrame(
            np.random.randn(100, len(self.tickers)) + 100, 
            index=dates, 
            columns=self.tickers
        )

    @patch('script.yf.download')
    def test_get_market_data_success(self, mock_download):
        # Setup mock for MultiIndex columns
        mock_df = pd.DataFrame(
            {('Adj Close', 'AAPL'): [150.0, 151.0], ('Adj Close', 'MSFT'): [300.0, 301.0]}
        )
        mock_download.return_value = mock_df
        
        result = script.get_market_data()
        
        self.assertIn('AAPL', result.columns)
        self.assertIn('MSFT', result.columns)
        self.assertEqual(len(result), 2)

    @patch('script.yf.download')
    def test_get_market_data_fallback_to_close(self, mock_download):
        # Setup mock with 'Close' instead of 'Adj Close'
        mock_df = pd.DataFrame(
            {('Close', 'AAPL'): [150.0, 151.0]}
        )
        mock_download.return_value = mock_df
        
        result = script.get_market_data()
        self.assertIn('AAPL', result.columns)

    @patch('script.yf.download')
    def test_get_market_data_empty(self, mock_download):
        mock_download.return_value = pd.DataFrame()
        result = script.get_market_data()
        self.assertTrue(result.empty)

    def test_analyze_m7_technicals_neutral(self):
        # Min=100, Max=200, Current=150 (Neutral)
        prices = pd.DataFrame(index=pd.date_range('2025-01-01', periods=200))
        for ticker in self.tickers:
            series = [150.0] * 200
            series[120] = 100.0 # Low
            series[140] = 200.0 # High
            series[-1] = 150.0  # Current
            prices[ticker] = series
        
        analysis = script.analyze_m7_technicals(prices)
        self.assertEqual(analysis.loc['AAPL', 'Status'], 'NEUTRAL')

    def test_analyze_m7_technicals_testing_support(self):
        # Min=100, Current=102 (within 3% buffer of 100)
        prices = pd.DataFrame(index=pd.date_range('2025-01-01', periods=200))
        for ticker in self.tickers:
            series = [150.0] * 200
            series[120] = 100.0 # Previous Low
            series[-1] = 102.0  # Current (2% above low)
            prices[ticker] = series

        analysis = script.analyze_m7_technicals(prices)
        self.assertEqual(analysis.loc['AAPL', 'Status'], 'TESTING SUPPORT ⚠️')

    def test_analyze_m7_technicals_broken_support(self):
        # Current is the new low of the window
        prices = pd.DataFrame(index=pd.date_range('2025-01-01', periods=200))
        for ticker in self.tickers:
            series = [150.0] * 200
            series[120] = 100.0 # Previous Low
            series[-1] = 99.0   # Current (New minimum)
            prices[ticker] = series

        analysis = script.analyze_m7_technicals(prices)
        self.assertEqual(analysis.loc['AAPL', 'Status'], 'BROKEN SUPPORT 🚨')

    @patch('script.web.DataReader')
    def test_get_macro_data_no_key(self, mock_reader):
        script.FRED_API_KEY = 'YOUR_FRED_API_KEY_HERE'
        result = script.get_macro_data()
        self.assertIsNone(result)
        mock_reader.assert_not_called()

if __name__ == '__main__':
    unittest.main()
