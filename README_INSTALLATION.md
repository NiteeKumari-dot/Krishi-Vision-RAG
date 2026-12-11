# Krishi-Vision RAG — Gmail API OAuth 2.0 build

## Email delivery has changed

This build no longer uses Gmail SMTP or Google App Passwords. Both registration verification codes and Contact-page enquiries are sent through the Gmail API using OAuth 2.0.

### One-time Google Cloud setup

1. Open https://console.cloud.google.com/ and create/select a Google Cloud project.
2. Enable **Gmail API** for that project (APIs & Services → Library → Gmail API → Enable).
3. Configure the OAuth consent screen / Google Auth Platform. For a personal local test, choose **External** if prompted, enter an application name and support email, and add the Gmail account you will authorize as a **Test user** while the app is in Testing mode.
4. Create an OAuth client: APIs & Services → Credentials → Create Credentials → OAuth client ID → **Desktop app**.
5. Download the client JSON. Rename it `credentials.json` and place it in the same folder as `app.py`.
6. Do not upload `credentials.json` or `data/gmail_token.json` to GitHub or share them. Both are excluded by `.gitignore`.
7. Install project requirements and run the app. Open **Sign Up** and click **Connect Gmail with Google**. A browser window will open; sign in to the Gmail account that should send mail and approve the requested Gmail send permission.
8. After Google confirms authorization, the app saves a refreshable token to `data/gmail_token.json`. You can then register an account and receive the OTP.

### Important Google testing-mode note

Gmail's `gmail.send` permission is a sensitive OAuth scope. A personal development app can be kept in Testing mode with your own account added as a test user, but Google may show an unverified-app warning and test-mode refresh tokens for scopes beyond basic identity can expire after seven days. If the token expires, use **Disconnect Gmail** and **Connect Gmail with Google** again. For use by the public, complete Google's OAuth verification / publishing requirements and review its restricted/sensitive-scope policies. Do not ask users to authorize an unverified personal development app as a production service.

### Contact form

Set `PROJECT_CONTACT_EMAIL` in `.env` to the mailbox that should receive website enquiries. The authorized Gmail account sends the message; `Reply-To` is set to the visitor's submitted email address.

### Configuration

Copy `.env.example` to `.env` and configure the existing Groq and optional Qdrant settings. Email-related variables are now:

- `GOOGLE_OAUTH_CLIENT_FILE=credentials.json`
- `GOOGLE_OAUTH_TOKEN_FILE=data/gmail_token.json`
- `GMAIL_SENDER_EMAIL=your_authorized_gmail@gmail.com`
- `PROJECT_CONTACT_EMAIL=your_project_inbox@example.com`

Set `GMAIL_SENDER_EMAIL` to the same Gmail address that completes OAuth. The app uses this configured address as the message sender and deliberately avoids calling Gmail `users.getProfile()`, so it does not need a broader Gmail read scope. There is no `SMTP_HOST`, `SMTP_PORT`, `SMTP_USERNAME`, `SMTP_PASSWORD`, or `SMTP_FROM` requirement in this build.

## Install and run (Windows / VS Code PowerShell)

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m py_compile app.py
python -m unittest discover -s tests -v
streamlit run app.py
```

If PowerShell blocks activation, run the install commands using `.venv\Scripts\python.exe` directly, or use `START_KRISHI_VISION.bat`.

## Local-only OAuth design

This project currently targets local execution from VS Code. It uses Google's Desktop OAuth flow with a temporary localhost callback. A hosted deployment needs a different web-server OAuth redirect flow and secure token storage; do not deploy this local callback implementation unchanged to a public server.

## Other project functions

The Streamlit UI, Groq vision/text models, FastEmbed, Qdrant, semantic search, diagnosis workflow, account database, OTP expiry/attempt controls, profile controls and browser-navigation logic are retained. Successful API acceptance confirms that Gmail accepted the send request; inbox placement is still controlled by Gmail and recipient mail providers. Check spam if a message is not visible.
