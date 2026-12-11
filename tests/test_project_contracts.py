import ast
import re
import unittest
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "app.py"
SOURCE = APP.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)

def load_pure_helpers():
    names = {"is_valid_email", "get_navigation_options", "resolve_navigation_page"}
    nodes = [n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name in names]
    namespace = {"re": re}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(APP), "exec"), namespace)
    return namespace

HELPERS = load_pure_helpers()

class NavigationAndValidationTests(unittest.TestCase):
    def test_email_validation(self):
        valid = HELPERS["is_valid_email"]
        self.assertTrue(valid("farmer@example.com"))
        self.assertTrue(valid("name.surname+test@gmail.com"))
        self.assertFalse(valid("missing-at-sign"))
        self.assertFalse(valid("missing-domain@"))
        self.assertFalse(valid("two@@example.com"))

    def test_public_navigation_contains_search_and_excludes_admin_pages(self):
        options = HELPERS["get_navigation_options"](False)
        self.assertIn("Search", options)
        self.assertNotIn("Knowledge Base", options)
        self.assertNotIn("Evaluation", options)

    def test_authenticated_navigation(self):
        options = HELPERS["get_navigation_options"](True)
        self.assertIn("Dashboard", options)
        self.assertIn("Crop Diagnosis", options)
        self.assertIn("Search", options)
        self.assertNotIn("Knowledge Base", options)
        self.assertNotIn("Evaluation", options)

    def test_redirect_has_priority_over_stale_url(self):
        resolve = HELPERS["resolve_navigation_page"]
        options = ["Home", "Login", "Search"]
        self.assertEqual(
            resolve("Home", "Login", options, "Home", False),
            "Login",
        )

    def test_browser_history_page_is_restored(self):
        resolve = HELPERS["resolve_navigation_page"]
        options = ["Home", "About Us", "Search"]
        self.assertEqual(
            resolve("About Us", None, options, "Home", False),
            "About Us",
        )

class SourceContractTests(unittest.TestCase):
    def test_navigation_callback_is_wired(self):
        self.assertIn("def _on_navigation_change()", SOURCE)
        self.assertIn("on_change=_on_navigation_change", SOURCE)

    def test_semantic_search_uses_qdrant_query_points(self):
        self.assertIn("def semantic_search_knowledge(", SOURCE)
        self.assertIn("client.query_points(", SOURCE)

    def test_demo_otp_is_not_shown(self):
        self.assertNotIn("LOCAL DEMO VERIFICATION CODE", SOURCE)
        self.assertNotIn('st.code(st.session_state["kv_dev_otp"]', SOURCE)

    def test_email_failure_does_not_claim_success(self):
        start = SOURCE.index("def _register_account(")
        end = SOURCE.index("def _resend_verification_email(", start)
        register_source = SOURCE[start:end]
        self.assertIn("_send_verification_email(email, code)", register_source)
        self.assertIn("return False,", register_source)
        self.assertIn("No account was created", register_source)
        self.assertIn("Connect Gmail with Google OAuth", register_source)

    def test_smtp_app_password_authentication_is_removed(self):
        self.assertNotIn("import smtplib", SOURCE)
        self.assertNotIn("SMTP_PASSWORD", SOURCE)
        self.assertNotIn("SMTP_HOST", SOURCE)

    def test_oauth_client_and_token_are_ignored(self):
        ignore = (APP.parent / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("credentials.json", ignore)
        self.assertIn("data/gmail_token.json", ignore)


    def test_gmail_send_uses_least_privilege_without_profile_read_scope(self):
        self.assertIn('GMAIL_SENDER_EMAIL', SOURCE)
        self.assertNotIn('getProfile(userId="me")', SOURCE)
        self.assertIn('https://www.googleapis.com/auth/gmail.send', SOURCE)

    def test_project_integrations_remain(self):
        for token in (
            "from fastembed import TextEmbedding",
            "from qdrant_client import QdrantClient",
            "from groq import Groq",
            "def run_vision_diagnosis(",
            "def _send_contact_enquiry(",
            "HERO_VIDEO_URL",
            "from google_auth_oauthlib.flow import InstalledAppFlow",
            "https://www.googleapis.com/auth/gmail.send",
            "def _authorize_gmail_api(",
            "def _gmail_send_message(",
        ):
            self.assertIn(token, SOURCE)

if __name__ == "__main__":
    unittest.main(verbosity=2)
