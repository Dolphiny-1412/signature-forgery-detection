# 🚀 How to Run the Signature Verification System

## Quick Start (Easiest Way)

### Option 1: Run Streamlit App Only (Recommended)

**For Windows:**
```bash
streamlit run streamlit_app.py
```

**For Mac/Linux:**
```bash
streamlit run streamlit_app.py
```

Then open your browser to: **http://localhost:8501**

---

### Option 2: Use the Batch File (Windows)

Double-click **`start_simple.bat`** or run:
```bash
start_simple.bat
```

This will:
- Start the Streamlit app
- Open it in your browser automatically

---

### Option 3: Run Both API and Frontend (Full System)

**For Windows:**
Double-click **`run_app.bat`** or run:
```bash
run_app.bat
```

This will:
- Start the FastAPI backend (port 8000)
- Start the Streamlit frontend (port 8502)
- Open the web interface automatically

**For Mac/Linux:**
```bash
# Terminal 1 - Start API
python api_server.py --host 0.0.0.0 --port 8000

# Terminal 2 - Start Streamlit
streamlit run streamlit_app.py
```

---

## 📋 Prerequisites

### 1. Install Python Dependencies

Make sure you have all required packages installed:

```bash
pip install -r requirements.txt
```

### 2. Check Model Checkpoints

The app works best if you have model checkpoints. Check if they exist:
- `checkpoints/best_checkpoint.pth`
- `checkpoints/siamese_cnn/best_checkpoint.pth`

**Note:** The app will work in "demo mode" without checkpoints, but with simulated results.

---

## 🎯 Step-by-Step Instructions

### Step 1: Open Terminal/Command Prompt

- **Windows**: Press `Win + R`, type `cmd`, press Enter
- **Mac**: Press `Cmd + Space`, type `Terminal`, press Enter
- **Linux**: Press `Ctrl + Alt + T`

### Step 2: Navigate to Project Directory

```bash
cd "C:\Users\Youss\Desktop\College\M.A.H.E\Signature verification"
```

### Step 3: Run the App

```bash
streamlit run streamlit_app.py
```

### Step 4: Open in Browser

The terminal will show:
```
You can now view your Streamlit app in your browser.

Local URL: http://localhost:8501
Network URL: http://192.168.x.x:8501
```

**Click the URL or copy it to your browser!**

---

## 🌐 Accessing the App

Once running, you can access:

- **Streamlit App**: http://localhost:8501
- **API Docs** (if API is running): http://localhost:8000/docs

---

## ⚙️ Configuration

### Change Port (if 8501 is busy)

```bash
streamlit run streamlit_app.py --server.port 8502
```

### Run on Network (accessible from other devices)

```bash
streamlit run streamlit_app.py --server.address 0.0.0.0
```

---

## 🐛 Troubleshooting

### Issue: "streamlit: command not found"

**Solution:**
```bash
pip install streamlit
```

### Issue: "Module not found"

**Solution:**
```bash
pip install -r requirements.txt
```

### Issue: Port already in use

**Solution:**
- Use a different port: `streamlit run streamlit_app.py --server.port 8502`
- Or close the other application using port 8501

### Issue: Model not loading

**Solution:**
- The app will work in "demo mode" without checkpoints
- To use real models, ensure checkpoints exist in `checkpoints/` folder
- Check the sidebar - it will show "Demo Mode" if no model is loaded

### Issue: Browser doesn't open automatically

**Solution:**
- Manually open: http://localhost:8501
- Check the terminal for the exact URL

---

## ✅ Verify It's Working

When the app starts, you should see:

1. **Terminal output** showing:
   ```
   You can now view your Streamlit app in your browser.
   ```

2. **Browser opens** (or manually go to http://localhost:8501)

3. **App interface** shows:
   - Header: "✍️ AI-Powered Signature Verification"
   - Tabs: Verification, Draw Signature, Upload Signatures, Model Info, AI Assistant
   - Sidebar with settings

---

## 🎉 You're Ready!

Once the app is running, you can:

- ✅ **Verify signatures** - Compare two signatures
- ✅ **Draw signatures** - Use the interactive canvas
- ✅ **Upload signatures** - Upload image files
- ✅ **View model info** - See system details
- ✅ **Chat with AI** - Ask questions about the system
- ✅ **Toggle theme** - Switch between light/dark mode

---

## 🛑 Stopping the App

To stop the app:
- Press `Ctrl + C` in the terminal
- Or close the terminal window

---

## 📞 Need Help?

If you encounter issues:
1. Check that all dependencies are installed: `pip install -r requirements.txt`
2. Verify Python version: `python --version` (should be 3.9+)
3. Check the terminal for error messages
4. Make sure port 8501 is not being used by another application

---

**Happy Running! 🚀**
