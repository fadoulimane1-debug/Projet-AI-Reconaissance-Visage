"""
Quick Start Guide - Face Recognition Application
Follow these steps to get up and running in minutes
"""

# ============================================================================
# STEP 1: ENVIRONMENT SETUP
# ============================================================================

print("""
┌─────────────────────────────────────────────────────────────────┐
│ STEP 1: Install Dependencies                                   │
└─────────────────────────────────────────────────────────────────┘

Run this command in your terminal/command prompt:

    pip install -r requirements.txt

This will install all required packages:
- streamlit (web framework)
- scikit-learn (ML algorithms)
- numpy, scipy (numerical computing)
- opencv-python (image processing)
- matplotlib, seaborn (visualization)
- Pillow (image handling)
""")

# ============================================================================
# STEP 2: LAUNCH APPLICATION
# ============================================================================

print("""
┌─────────────────────────────────────────────────────────────────┐
│ STEP 2: Launch the Application                                  │
└─────────────────────────────────────────────────────────────────┘

Run this command in your terminal:

    streamlit run app.py

This will:
1. Start the Streamlit server
2. Open your default web browser
3. Display the application at http://localhost:8501

If it doesn't open automatically, copy-paste the URL into your browser.
""")

# ============================================================================
# STEP 3: CONFIGURE AND TRAIN
# ============================================================================

print("""
┌─────────────────────────────────────────────────────────────────┐
│ STEP 3: Configure and Train the Model                           │
└─────────────────────────────────────────────────────────────────┘

In the LEFT SIDEBAR:

1. Adjust settings:
   - Number of people: 10-70 (start with 20 for quick testing)
   - Minimum images: 50 (lower = more images)
   - PCA components: 50 (good balance)
   - KNN k value: 5 (neighbors to consider)

2. Click "🚀 Load Data & Train Model" button

3. Wait for training (first run downloads ~300MB dataset)
   - Shows: sample faces, training accuracy
   - Takes 3-10 minutes depending on settings

4. Review the evaluation metrics:
   - Accuracy scores
   - Confusion matrix
   - Classification report
""")

# ============================================================================
# STEP 4: TEST PREDICTIONS
# ============================================================================

print("""
┌─────────────────────────────────────────────────────────────────┐
│ STEP 4: Make Predictions                                        │
└─────────────────────────────────────────────────────────────────┘

1. Scroll down to "🔍 Face Recognition - Upload & Predict"

2. Click "Upload a face image" and select a JPG/PNG file

3. The app will:
   - Display original and processed image
   - Extract facial features
   - Identify the person
   - Show confidence scores

4. The results include:
   - Predicted person name
   - Top k nearest neighbors
   - Confidence scores
   - Distance visualization
""")

# ============================================================================
# ADVANCED USAGE
# ============================================================================

print("""
┌─────────────────────────────────────────────────────────────────┐
│ ADVANCED: Using Test Script                                     │
└─────────────────────────────────────────────────────────────────┘

For development/testing without web interface:

    python test_script.py

This script:
- Tests LPQ feature extraction
- Trains a model with limited data
- Evaluates accuracy
- Visualizes confusion matrix
- Tests different k values
""")

# ============================================================================
# TROUBLESHOOTING
# ============================================================================

print("""
┌─────────────────────────────────────────────────────────────────┐
│ TROUBLESHOOTING                                                 │
└─────────────────────────────────────────────────────────────────┘

Problem: "ModuleNotFoundError: No module named 'streamlit'"
Solution: Run: pip install -r requirements.txt

---

Problem: "Memory Error" or "slow performance"
Solution: 
  - Reduce number of people (e.g., 10 instead of 30)
  - Lower PCA components (e.g., 30 instead of 50)
  - Check system RAM usage

---

Problem: "Dataset download fails"
Solution:
  - Check internet connection
  - Ensure ~/lfw_data folder is writable
  - Manually delete ~/lfw_data and retry

---

Problem: "Low accuracy"
Solution:
  - Increase number of people in dataset
  - Increase PCA components
  - Try different k values (3, 5, 7, 9)
  - Use higher quality test images

---

Problem: "Uploaded image not recognized"
Solution:
  - Ensure image has clear face
  - Try images from the LFW dataset
  - Reduce image size if too large
  - Check image format (JPG/PNG best)
""")

# ============================================================================
# CONFIGURATION FILES
# ============================================================================

print("""
┌─────────────────────────────────────────────────────────────────┐
│ CONFIGURATION                                                   │
└─────────────────────────────────────────────────────────────────┘

Edit config.py to customize:
  - Default dataset parameters
  - UI settings
  - Feature extraction options
  - Performance settings

No need to edit config.py for basic usage - UI controls everything!
""")

# ============================================================================
# PROJECT STRUCTURE
# ============================================================================

print("""
┌─────────────────────────────────────────────────────────────────┐
│ PROJECT FILES                                                   │
└─────────────────────────────────────────────────────────────────┘

app.py                  → Main Streamlit web application
feature_extraction.py   → LPQ, PCA, KNN implementations
test_script.py          → Command-line testing script
config.py               → Configuration settings
requirements.txt        → Python dependencies
README.md               → Full documentation
QUICKSTART.py           → This file
""")

# ============================================================================
# EXAMPLE WORKFLOW
# ============================================================================

print("""
┌─────────────────────────────────────────────────────────────────┐
│ TYPICAL WORKFLOW (First Time)                                   │
└─────────────────────────────────────────────────────────────────┘

1. Open terminal/command prompt
2. Navigate to project folder: cd path/to/AI_PROJECT
3. Install dependencies: pip install -r requirements.txt
4. Launch app: streamlit run app.py
5. Sidebar: Accept defaults or adjust
6. Click: "Load Data & Train Model" button
7. Wait: 5-10 minutes for first run
8. Explore: Click through evaluation metrics
9. Upload: Test with a face image
10. Adjust: Try different k values
11. Stop: Press Ctrl+C in terminal to stop
""")

# ============================================================================
# PERFORMANCE BENCHMARKS
# ============================================================================

print("""
┌─────────────────────────────────────────────────────────────────┐
│ TYPICAL PERFORMANCE (Modern Computer)                           │
└─────────────────────────────────────────────────────────────────┘

Settings: 20 people, 50 PCA components, ~3000 images

- Dataset download:        5-10 minutes (first run only)
- Feature extraction:      3-5 minutes
- PCA + KNN training:      1-2 minutes
- Single prediction:       <1 second
- Classification report:   <2 seconds

Total first run:           ~15-20 minutes
Subsequent runs (cached):  ~5-10 minutes
""")

# ============================================================================
# GETTING HELP
# ============================================================================

print("""
┌─────────────────────────────────────────────────────────────────┐
│ GETTING HELP                                                    │
└─────────────────────────────────────────────────────────────────┘

1. Read README.md for full documentation
2. Check config.py for all available settings
3. Look at feature_extraction.py for technical details
4. Run test_script.py to test components
5. Check Streamlit docs: https://docs.streamlit.io/
6. Check Scikit-learn docs: https://scikit-learn.org/

Happy classifying! 🚀
""")

print("\n✅ Quickstart guide loaded successfully!\n")
