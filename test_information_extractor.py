import unittest
from information_extractor import extract_receipt_info, _verified_discount


class InformationExtractorTests(unittest.TestCase):
    def test_extracts_date_total_and_items(self):
        text = "STARBUCKS\n2026-10-25\nAmericano 4,500\nLatte 5,000\nTOTAL 9,500 KRW"
        result = extract_receipt_info(text)
        self.assertEqual(result["date"], "2026-10-25")
        self.assertEqual(result["total"], 9500)
        self.assertEqual(len(result["items"]), 2)
        self.assertEqual(result["items"][0]["price"], 4500)

    def test_korean_date_and_total(self):
        text = "카페 별\n2026년 10월 25일\n아메리카노 4,500원\n합계 4,500원"
        result = extract_receipt_info(text)
        self.assertEqual(result["date"], "2026-10-25")
        self.assertEqual(result["total"], 4500)

    def test_apparel_receipt_separate_title_sku_and_price_rows(self):
        text = """8 seconds
2026-10-30
1. PANTS (LONG)
456X21MMW4XL OFS 1 49,900
49,900
2. SWEATER (PULLOVER)
456X51CCAHXL OAG 1 59,900
59,900
3. BAG (UNISEX/SPORTS)
1931D4WN1AF 1 100
100
정 상 109,900
부 가 세 9,990
결제금액 109,900
카드결제 99,900
상품권 10,000
TEL: 070-7799-0095
"""
        result = extract_receipt_info(text)
        self.assertEqual(result["date"], "2026-10-30")
        self.assertEqual(result["total"], 109900)
        self.assertEqual([item["name"] for item in result["items"]], [
            "PANTS (LONG)", "SWEATER (PULLOVER)", "BAG (UNISEX/SPORTS)"
        ])
        self.assertEqual([item["price"] for item in result["items"]], [49900, 59900, 100])

    def test_ocr_zero_and_semicolon_normalization(self):
        text = "Cafe\nAmericano 4;5OO\nTOTAL 4;5OO"
        result = extract_receipt_info(text)
        self.assertEqual(result["total"], 4500)
        self.assertEqual(result["items"][0]["price"], 4500)

    def test_total_fallback_when_ocr_misses_total_label(self):
        text = """PANTS (LONG)
49,900
SWEATER (PULLOVER)
59,900
109,900
109,900
99,900
10,000
부가세 9,990
카드 결제금액 99,900
"""
        result = extract_receipt_info(text)
        self.assertEqual(result["total"], 109900)

    def test_bounding_boxes_are_grouped_left_to_right(self):
        def box(x1, y1, x2, y2):
            return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        ocr = {
            "text": "",
            "lines": [
                {"text": "49,900", "box": box(400, 100, 470, 120), "confidence": .9},
                {"text": "1. PANTS (LONG)", "box": box(20, 100, 180, 120), "confidence": .9},
                {"text": "2026-10-30", "box": box(20, 50, 140, 70), "confidence": .9},
                {"text": "TOTAL 49,900", "box": box(20, 160, 180, 180), "confidence": .9},
            ],
        }
        result = extract_receipt_info(ocr)
        self.assertEqual(result["date"], "2026-10-30")
        self.assertEqual(result["total"], 49900)
        self.assertEqual(result["items"][0]["name"], "PANTS (LONG)")
        self.assertEqual(result["items"][0]["price"], 49900)

    def test_empty_raw_text_falls_back_to_lines(self):
        result = extract_receipt_info({"text": "", "lines": ["2026-10-25", "TOTAL 1,500"]})
        self.assertEqual(result["date"], "2026-10-25")
        self.assertEqual(result["total"], 1500)

    def test_korean_receipt_items_merchant_and_tax_reconciliation(self):
        def box(x1, y1, x2, y2):
            return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

        def entry(text, x1, y1, x2, y2, confidence=0.9):
            return {"text": text, "box": box(x1, y1, x2, y2), "confidence": confidence}

        ocr = {
            "text": "2026-10-28\nTotal 6,300\n부가세 572\n빼도날드중계점",
            "lines": [
                entry("OTY ITEM", 20, 90, 130, 115),
                entry("더불 불고기 버거", 30, 120, 250, 148),
                entry("4,700", 410, 120, 480, 148),
                entry("후렌치 후라이-M단품", 30, 155, 290, 183),
                entry("2,600", 410, 155, 480, 183),
                entry("탄산음료 씨선택", 30, 190, 250, 218),
                entry("2,000", 410, 190, 480, 218),
                entry("맥도날드 앱 쿠폰", 30, 225, 260, 253),
                entry("3,000", 410, 225, 480, 253),
                entry("Suhtotal", 20, 265, 130, 290),
                entry("Total 6,300", 20, 300, 480, 325),
                entry("부가세 572", 20, 340, 480, 365),
                entry("빼도날드중계점", 20, 390, 250, 418),
            ],
        }
        result = extract_receipt_info(ocr)
        self.assertEqual(result["merchant"], "맥도날드중계점")
        self.assertEqual(result["date"], "2026-10-28")
        self.assertEqual([item["price"] for item in result["items"]], [4700, 2600, 2000])
        self.assertEqual([item["name"] for item in result["items"]], [
            "더블 불고기 버거", "후렌치 후라이-M단품", "탄산음료 M"
        ])
        self.assertEqual(result["validation"]["item_count"], 3)
        self.assertEqual(result["validation"]["item_sum"], 9300)
        self.assertEqual(result["total"], 6300)
        self.assertEqual(result["discount"], 3000)
        self.assertEqual(result["currency"], "KRW")
        self.assertEqual(result["validation"]["taxable_amount"], 5728)
        self.assertEqual(result["validation"]["vat_amount"], 572)


    def test_discount_guard(self):
        cases = [
            (["합계 19,000"], 29000, 19000, None),
            (["맥도날드 업 구론", "3,000"], 9300, 6300, 3000),
            (["할인 -3,000"], 9300, 6300, 3000),
            (["쿠폰", "2,000"], 9300, 6300, None),
            ([], 19000, 19000, 0),
            ([], 15000, 19000, None),
            ([], None, 19000, None),
        ]
        for lines, item_sum, total, expected in cases:
            with self.subTest(lines=lines, item_sum=item_sum):
                self.assertEqual(_verified_discount(lines, item_sum, total), expected)

    def test_mixed_tax_estimate(self):
        result = extract_receipt_info("합계 16,000\n면세금액 5,000\n부가세 1,000")
        v = result["validation"]
        self.assertEqual(result["total"], 16000)
        self.assertEqual(v["taxable_amount"], 10000)
        self.assertEqual(v["tax_free_amount"], 5000)
        self.assertEqual(v["taxable_source"], "estimated")
        self.assertIsNone(v["total_matches_tax_plus_vat"])

    def test_estimated_tax_is_not_independent_validation(self):
        v = extract_receipt_info("합계 11,000\n부가세 1,000")["validation"]
        self.assertEqual(v["taxable_amount"], 10000)
        self.assertEqual(v["taxable_source"], "estimated")
        self.assertIsNone(v["total_matches_tax_plus_vat"])


if __name__ == "__main__":
    unittest.main()
