# 🚀 Deployment Guide - Signature Verification System

This guide will help you deploy your AI-Powered Signature Verification System to the cloud so it can be accessed via a URL.

## 📋 Table of Contents

1. [Streamlit Cloud (Recommended - Easiest)](#streamlit-cloud-recommended)
2. [Railway](#railway)
3. [Render](#render)
4. [Heroku](#heroku)
5. [Docker Deployment](#docker-deployment)
6. [Troubleshooting](#troubleshooting)

---

## 🌟 Streamlit Cloud (Recommended - Easiest)

**Streamlit Cloud is the easiest way to deploy your Streamlit app. It's free and takes just a few minutes!**

### Prerequisites
- GitHub account
- Your code pushed to a GitHub repository

### Step-by-Step Deployment

#### 1. Push Your Code to GitHub

```bash
# If you haven't already, initialize git and push to GitHub
git init
git add .
git commit -m "Initial commit - Signature Verification System"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/signature-verification.git
git push -u origin main
```

#### 2. Deploy to Streamlit Cloud

1. **Go to [Streamlit Cloud](https://streamlit.io/cloud)**
2. **Sign in with GitHub**
3. **Click "New app"**
4. **Select your repository** and branch (usually `main`)
5. **Set the main file path**: `streamlit_app.py`
6. **Click "Deploy"**

That's it! Your app will be live at: `https://YOUR-APP-NAME.streamlit.app`

### Important Notes for Streamlit Cloud

- **Model Checkpoints**: ⚠️ **IMPORTANT** - Your `.gitignore` excludes `checkpoints/`. You need to include them for deployment:
  - See `include_checkpoints_for_deployment.md` for instructions
  - Option 1: Remove `checkpoints/` from `.gitignore` and commit (if <100MB)
  - Option 2: Use Git LFS for larger files
  - Option 3: Use external storage and download on startup
- **Environment Variables**: Add secrets in Streamlit Cloud settings:
  - `OPENAI_API_KEY` (if using AI Assistant with OpenAI)
- **File Size Limits**: Free tier has limits, but model checkpoints (~31MB) should be fine
- **Auto-deploy**: Every push to your main branch will automatically redeploy

### Quick Deploy Checklist

- [ ] Code pushed to GitHub
- [ ] `streamlit_app.py` is in the root directory
- [ ] `requirements.txt` is up to date
- [ ] Model checkpoints are in the repository (or use Git LFS)
- [ ] Tested locally with `streamlit run streamlit_app.py`

---

## 🚂 Railway

Railway is another great option with a free tier and easy deployment.

### Step 1: Install Railway CLI

```bash
# Windows (PowerShell)
iwr https://railway.app/install.ps1 | iex

# Mac/Linux
curl -fsSL https://railway.app/install.sh | sh
```

### Step 2: Create Railway Project

```bash
# Login to Railway
railway login

# Initialize project
railway init

# Deploy
railway up
```

### Step 3: Configure Railway

1. **Set start command**: `streamlit run streamlit_app.py --server.port $PORT --server.address 0.0.0.0`
2. **Add environment variables** (if needed):
   - `OPENAI_API_KEY`
3. **Set port**: Railway will automatically set `$PORT`

### Railway Configuration File

Create `railway.json`:

```json
{
  "$schema": "https://railway.app/railway.schema.json",
  "build": {
    "builder": "NIXPACKS"
  },
  "deploy": {
    "startCommand": "streamlit run streamlit_app.py --server.port $PORT --server.address 0.0.0.0",
    "restartPolicyType": "ON_FAILURE",
    "restartPolicyMaxRetries": 10
  }
}
```

---

## 🎨 Render

Render offers free hosting with automatic deployments from GitHub.

### Step 1: Create `render.yaml`

Create a file named `render.yaml` in your project root:

```yaml
services:
  - type: web
    name: signature-verification
    env: python
    buildCommand: pip install -r requirements.txt
    startCommand: streamlit run streamlit_app.py --server.port $PORT --server.address 0.0.0.0
    envVars:
      - key: OPENAI_API_KEY
        sync: false
```

### Step 2: Deploy on Render

1. **Go to [Render Dashboard](https://dashboard.render.com)**
2. **Click "New +" → "Web Service"**
3. **Connect your GitHub repository**
4. **Configure**:
   - **Name**: signature-verification
   - **Environment**: Python 3
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `streamlit run streamlit_app.py --server.port $PORT --server.address 0.0.0.0`
5. **Add Environment Variables** (if needed)
6. **Click "Create Web Service"**

Your app will be live at: `https://signature-verification.onrender.com`

---

## 🟣 Heroku

### Step 1: Create `Procfile`

Create a file named `Procfile` (no extension) in your project root:

```
web: streamlit run streamlit_app.py --server.port=$PORT --server.address=0.0.0.0
```

### Step 2: Create `setup.sh`

Create `setup.sh`:

```bash
mkdir -p ~/.streamlit/

echo "\
[server]\n\
headless = true\n\
port = \$PORT\n\
enableCORS = false\n\
\n\
" > ~/.streamlit/config.toml
```

### Step 3: Update `requirements.txt`

Make sure `requirements.txt` includes all dependencies.

### Step 4: Deploy to Heroku

```bash
# Install Heroku CLI
# Download from: https://devcenter.heroku.com/articles/heroku-cli

# Login
heroku login

# Create app
heroku create signature-verification-app

# Set buildpack
heroku buildpacks:set heroku/python

# Deploy
git push heroku main

# Open app
heroku open
```

---

## 🐳 Docker Deployment

### Option 1: Docker Hub + Cloud Platform

1. **Build and push to Docker Hub**:

```bash
docker build -t yourusername/signature-verification .
docker push yourusername/signature-verification
```

2. **Deploy on any cloud platform** that supports Docker:
   - AWS ECS
   - Google Cloud Run
   - Azure Container Instances
   - DigitalOcean App Platform

### Option 2: Use Docker Compose

See `docker-compose.yml` for local deployment.

---

## 🔧 Pre-Deployment Checklist

Before deploying, make sure:

- [ ] **Test locally**: `streamlit run streamlit_app.py` works
- [ ] **Requirements**: All dependencies in `requirements.txt`
- [ ] **Model checkpoints**: Available in repository or external storage
- [ ] **Environment variables**: Documented and set in deployment platform
- [ ] **File paths**: Use relative paths (not absolute)
- [ ] **Port configuration**: App listens on `$PORT` or `0.0.0.0`
- [ ] **Git ignore**: `.env`, `__pycache__`, etc. are ignored

---

## 📝 Environment Variables

Set these in your deployment platform:

| Variable | Description | Required |
|----------|-------------|----------|
| `OPENAI_API_KEY` | For AI Assistant GPT responses | Optional |
| `PORT` | Server port (usually auto-set) | Auto |
| `PYTHONPATH` | Python path (usually auto-set) | Auto |

---

## 🐛 Troubleshooting

### Issue: App won't start

**Solution**: 
- Check logs in your deployment platform
- Verify `streamlit_app.py` is in root directory
- Ensure `requirements.txt` is complete

### Issue: Model not loading

**Solution**:
- Verify checkpoints are in repository
- Check file paths are relative
- Use Git LFS for large files (>100MB)

### Issue: Port binding error

**Solution**:
- Use `--server.port=$PORT` in start command
- Set `--server.address=0.0.0.0`

### Issue: Out of memory

**Solution**:
- Use CPU mode (set device='cpu' in code)
- Upgrade to higher tier
- Optimize model loading

---

## 🎯 Recommended: Streamlit Cloud

**For the easiest deployment experience, use Streamlit Cloud:**

✅ **Free tier available**  
✅ **Automatic deployments from GitHub**  
✅ **No credit card required**  
✅ **HTTPS by default**  
✅ **Custom subdomain**  
✅ **Easy environment variable management**

**Get started in 5 minutes:**
1. Push code to GitHub
2. Go to [streamlit.io/cloud](https://streamlit.io/cloud)
3. Connect repository
4. Deploy!

---

## 📞 Support

If you encounter issues:
1. Check deployment platform logs
2. Test locally first
3. Review this guide
4. Check platform-specific documentation

---

**Happy Deploying! 🚀**
