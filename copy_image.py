import shutil

src = r"C:\Users\nandi\.gemini\antigravity-ide\brain\7900255a-2287-498a-8a59-dfb04413955f\hero_agri_ai_1786432309196.png"
dst = r"c:\Users\nandi\Crop-Yield-Prediction\static\images\hero_agri_ai.png"

try:
    shutil.copy2(src, dst)
    print("Success")
except Exception as e:
    print(f"Error: {e}")
