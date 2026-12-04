import unittest

from server import app


class WebsiteServerTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_serves_dashboard_and_assets_with_api(self):
        page = self.client.get("/")
        javascript = self.client.get("/app.js")
        stylesheet = self.client.get("/styles.css")
        health = self.client.get("/api/health")

        self.assertEqual(page.status_code, 200)
        self.assertIn(b"Nasdaq ITCH benchmark", page.data)
        self.assertEqual(javascript.status_code, 200)
        self.assertIn(b"window.location.origin", javascript.data)
        self.assertEqual(stylesheet.status_code, 200)
        self.assertEqual(health.status_code, 200)
        page.close()
        javascript.close()
        stylesheet.close()
        health.close()


if __name__ == "__main__":
    unittest.main()
