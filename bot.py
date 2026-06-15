import telegram
from telegram import Update
from telegram.ext import Application, MessageHandler, filters, ContextTypes, CommandHandler
from groq import Groq
import asyncio
from datetime import datetime, time
import json
import os

# ============ قراءة المتغيرات من البيئة ============
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
GROQ_API = os.getenv("GROQ_API")
GROUP_CHAT_ID = os.getenv("GROUP_CHAT_ID")

# للتأكد من وجود المتغيرات
if not all([TELEGRAM_TOKEN, GROQ_API, GROUP_CHAT_ID]):
    raise ValueError("المتغيرات البيئية مفقودة! تأكد من TELEGRAM_TOKEN و GROQ_API و GROUP_CHAT_ID")

client = Groq(api_key=GROQ_API)
PROGRESS_FILE = "ml_progress.json"

# ============ خطة التعلم الكاملة ============
ML_PLAN = {
    1: "مقدمة في تعلم الآلة: تعريفه، أنواعه (Supervised, Unsupervised, Reinforcement)، الفرق بين الذكاء الاصطناعي وتعلم الآلة والتعلم العميق، دورة حياة مشروع تعلم الآلة",
    2: "المصطلحات الأساسية في تعلم الآلة: Features, Labels, Training/Testing Data, Model, Overfitting vs Underfitting, Bias-Variance Tradeoff شرح مفصل مع أمثلة",
    3: "أنواع البيانات في تعلم الآلة: Numerical (Continuous, Discrete), Categorical (Nominal, Ordinal), Text, Images، طرق التعامل مع كل نوع",
    4: "تقسيم البيانات: Train/Test Split، Validation Set، Cross-Validation (K-Fold, Stratified K-Fold)، Leave-One-Out، متى نستخدم كل طريقة",
    5: "مقاييس التقييم - التصنيف: Accuracy, Precision, Recall, F1-Score, Confusion Matrix, ROC Curve, AUC، شرح كل مقياس ومتى نستخدمه",
    6: "مقاييس التقييم - الانحدار: MAE, MSE, RMSE, R² Score, Adjusted R²، الفروقات بينهم وأهمية كل مقياس",
    7: "تنظيف البيانات - القيم المفقودة Missing Values: أنواعها (MCAR, MAR, MNAR)، طرق الكشف عنها، استراتيجيات التعامل: الحذف، التعبئة بـ mean/median/mode، التعبئة المتقدمة باستخدام KNN و MICE",
    8: "تنظيف البيانات - القيم المتطرفة Outliers: ما هي، طرق الكشف (Z-Score, IQR, Isolation Forest)، طرق التعامل: الحذف، التحويل، Winsorization، متى نحتفظ بها",
    9: "تنظيف البيانات - التكرارات Duplicates: تأثيرها على النموذج، طرق الكشف والحذف، التعامل مع البيانات شبه المتطابقة",
    10: "تنظيف البيانات - أخطاء البيانات Data Errors: الأخطاء الإملائية، التناقضات، التنسيقات المختلفة، توحيد البيانات، استخدام Regular Expressions للتنظيف",
    11: "تحويل البيانات - التطبيع Normalization: Min-Max Scaling، Max Abs Scaling، متى نستخدمها، تأثيرها على الخوارزميات المختلفة",
    12: "تحويل البيانات - التوحيد Standardization: Z-Score Standardization، Robust Scaling، الفرق بين normalization و standardization، أي الخوارزميات تحتاجها",
    13: "تحويل البيانات - الترميز Encoding: Label Encoding, One-Hot Encoding, Ordinal Encoding, Binary Encoding, Frequency Encoding, Target Encoding، متى نستخدم كل نوع",
    14: "تحويل البيانات - المتغيرات العددية: Log Transformation, Box-Cox, Yeo-Johnson، التعامل مع البيانات المنحرفة Skewed Data، متى نحول البيانات",
    15: "التعامل مع البيانات غير المتوازنة Imbalanced Data - الجزء 1: المشكلة وتأثيرها، طرق Under-sampling (Random, Tomek Links, NearMiss)",
    16: "التعامل مع البيانات غير المتوازنة Imbalanced Data - الجزء 2: طرق Over-sampling (Random, SMOTE, ADASYN, Borderline SMOTE)، الجمع بين under و over sampling",
    17: "التعامل مع البيانات غير المتوازنة Imbalanced Data - الجزء 3: استخدام Class Weights، تعديل Threshold، استخدام مقاييس تقييم مناسبة للبيانات غير المتوازنة",
    18: "تحليل البيانات الاستكشافي EDA - الجزء 1: ما هو EDA، أهميته، أنواع التحليل (Univariate, Bivariate, Multivariate)، الأسئلة اللي لازم نسألها في EDA",
    19: "تحليل البيانات الاستكشافي EDA - الجزء 2: الإحصاء الوصفي Descriptive Statistics: Mean, Median, Mode, Standard Deviation, Skewness, Kurtosis، رسم Box Plot وتحليله",
    20: "تحليل البيانات الاستكشافي EDA - الجزء 3: تحليل التوزيعات Distribution Analysis: Histograms, KDE Plots, QQ-Plots، اختبارات الطبيعية (Shapiro-Wilk, Kolmogorov-Smirnov)",
    21: "تحليل البيانات الاستكشافي EDA - الجزء 4: تحليل العلاقات بين المتغيرات العددية: Scatter Plots, Correlation Matrix, Heatmap, Pair Plots، تفسير معامل الارتباط Pearson و Spearman",
    22: "تحليل البيانات الاستكشافي EDA - الجزء 5: تحليل المتغيرات الفئوية: Bar Charts, Count Plots, Pie Charts، العلاقة بين المتغيرات الفئوية والعددية: Box Plots, Violin Plots, Swarm Plots",
    23: "تحليل البيانات الاستكشافي EDA - الجزء 6: تحليل البيانات متعدد المتغيرات: PCA للتصور، t-SNE، Parallel Coordinates، RadViz، متى نستخدم كل تقنية",
    24: "تحليل البيانات الاستكشافي EDA - الجزء 7: اكتشاف الأنماط والتوجهات: Time Series Analysis Basics، التحليل الموسمي، Trend Analysis",
    25: "تحليل البيانات الاستكشافي EDA - الجزء 8: تقارير EDA الآلية: Pandas Profiling (ydata-profiling)، SweetViz، AutoViz، D-Tale، مقارنة بين الأدوات",
    26: "هندسة الخصائص Feature Engineering - الجزء 1: ما هي، أهميتها، أنواعها، متى نحتاجها، الفرق بين Feature Engineering و Feature Selection",
    27: "هندسة الخصائص Feature Engineering - الجزء 2: إنشاء خصائص من المتغيرات العددية: العمليات الحسابية (جمع، طرح، ضرب، قسمة)، Polynomial Features، Binning/Discretization",
    28: "هندسة الخصائص Feature Engineering - الجزء 3: إنشاء خصائص من المتغيرات الزمنية: استخراج اليوم، الشهر، السنة، اليوم من الأسبوع، الربع السنوي، المواسم، الفروقات الزمنية، Cyclical Encoding",
    29: "هندسة الخصائص Feature Engineering - الجزء 4: إنشاء خصائص من المتغيرات الفئوية: Frequency Encoding، Target Encoding (K-Fold Target Encoding لمنع التسرب)، Count Encoding، Feature Hashing",
    30: "هندسة الخصائص Feature Engineering - الجزء 5: التعامل مع البيانات النصية: Bag of Words, TF-IDF, N-grams, Text Length, Word Count, Sentiment Score، استخراج الكلمات المفتاحية",
    31: "هندسة الخصائص Feature Engineering - الجزء 6: إنشاء خصائص تفاعلية Interaction Features: دمج متغيرين فأكثر، Group By ثم Aggregate، Statistical Features (mean, std, min, max per group)",
    32: "اختيار الخصائص Feature Selection - الجزء 1: Filter Methods: Correlation-Based, Chi-Square, ANOVA F-test, Mutual Information, Variance Threshold",
    33: "اختيار الخصائص Feature Selection - الجزء 2: Wrapper Methods: Forward Selection, Backward Elimination, Recursive Feature Elimination (RFE), Sequential Feature Selector",
    34: "اختيار الخصائص Feature Selection - الجزء 3: Embedded Methods: Lasso (L1 Regularization), Ridge (L2), Elastic Net, Tree-based Feature Importance, Permutation Importance",
    35: "تسرب البيانات Data Leakage: ما هو، أنواعه (Target Leakage, Train-Test Contamination)، كيف تكتشفه، كيف تتجنبه في Feature Engineering و Cross-Validation",
    36: "بناء Pipeline متكامل: دمج Preprocessing + Feature Engineering + Modeling في Pipeline واحد، ColumnTransformer، استخدام Pipeline مع Cross-Validation لمنع Data Leakage",
    37: "الانحدار الخطي Linear Regression - الجزء 1: المفهوم الرياضي، معادلة الخط المستقيم، دالة التكلفة (Cost Function)، طريقة المربعات الصغرى (OLS)، الانحدار البسيط والمتعدد",
    38: "الانحدار الخطي Linear Regression - الجزء 2: Gradient Descent بالتفصيل (Batch, Stochastic, Mini-Batch)، Learning Rate، convergence، تطبيق عملي على بيانات حقيقية",
    39: "الانحدار الخطي Linear Regression - الجزء 3: تطبيق متقدم باستخدام scikit-learn، تقييم النموذج، تحليل البواقي (Residuals)، Regularization (Ridge, Lasso, Elastic Net)",
    40: "الانحدار اللوجستي Logistic Regression: التصنيف الثنائي، Sigmoid Function، Threshold، Decision Boundary، Multi-class Classification (One-vs-Rest, Multinomial)",
    41: "شجرة القرار Decision Trees: المفهوم، Entropy، Gini Index، Information Gain، بناء الشجرة، Pruning لمنع Overfitting، تصور الشجرة",
    42: "الغابات العشوائية Random Forest: Bagging، Ensemble Learning، Feature Importance، Out-of-Bag Error، Hyperparameter Tuning",
    43: "Gradient Boosting Machines: XGBoost, LightGBM, CatBoost - شرح كل خوارزمية، الفروقات بينهم، المميزات والعيوب، متى نستخدم كل واحدة",
    44: "Support Vector Machines SVM: فكرة الهامش الأقصى، Support Vectors، Kernel Trick (Linear, Polynomial, RBF)، معامل C و Gamma، تطبيق عملي",
    45: "K-Nearest Neighbors KNN: فكرة الجيران الأقرب، مسافة Euclidean و Manhattan، اختيار K الأمثل، Weighted KNN، مميزات وعيوب",
    46: "K-Means Clustering: التجميع، اختيار عدد المجموعات K، Elbow Method، Silhouette Score، K-Means++، تطبيق عملي",
    47: "Principal Component Analysis PCA: تقليل الأبعاد، Explained Variance Ratio، اختيار عدد المكونات، تطبيق PCA قبل النمذجة، تصور البيانات عالية الأبعاد",
    48: "Cross-Validation بالتفصيل: K-Fold, Stratified K-Fold, Leave-One-Out, Time Series Split، متى نستخدم كل نوع، Grid Search مع Cross-Validation",
    49: "الشبكات العصبية Neural Networks - الجزء 1: Perceptron، طبقات الشبكة، Forward Propagation، Activation Functions (ReLU, Sigmoid, Tanh, Softmax)",
    50: "الشبكات العصبية Neural Networks - الجزء 2: Backpropagation، Gradient Descent Optimization، Vanishing/Exploding Gradient، Dropout، Batch Normalization",
    51: "TensorFlow و Keras: بناء أول شبكة عصبية، Compilation، Training، Callbacks (Early Stopping, Model Checkpoint)، حفظ وتحميل النموذج",
    52: "Convolutional Neural Networks CNN: Convolutional Layers، Filters/Kernels، Padding، Stride، Pooling Layers، بناء CNN للصور",
    53: "CNN Architectures: LeNet, AlexNet, VGG, ResNet، شرح الفروقات، متى نستخدم كل معمارية",
    54: "Transfer Learning: فكرة النقل، استخدام نماذج مدربة مسبقاً (VGG16, ResNet50, EfficientNet)، Fine-tuning vs Feature Extraction",
    55: "أساسيات معالجة اللغة الطبيعية NLP: Tokenization، Stemming، Lemmatization، Stop Words، التعامل مع اللغة العربية في NLP",
    56: "Word Embeddings و Text Vectorization: Bag of Words, TF-IDF, Word2Vec, GloVe, FastText، الفروقات والتطبيقات",
    57: "RNN و LSTM: معالجة التسلسلات، vanishing gradient، LSTM Architecture، GRU، تطبيق عملي على بيانات نصية أو زمنية",
    58: "Transformers و Attention Mechanism: Self-Attention، Multi-Head Attention، BERT، GPT، كيف تعمل، تطبيقاتها، Hugging Face",
    59: "نشر نماذج تعلم الآلة Deployment: Flask API، FastAPI، Streamlit، Docker، نشر على السحابة (AWS, GCP, Heroku, Railway)",
    60: "مشروع ختامي شامل: من البيانات الخام للنموذج المنشور - تحليل بيانات + Preprocessing + EDA + Feature Engineering + نمذجة + تقييم + نشر"
}

# ============ دوال التقدم ============
def load_progress():
    try:
        with open("progress.json", "r") as f:
            return json.load(f)
    except:
        return {"day": 1, "last_sent": ""}

def save_progress(data):
    with open("progress.json", "w") as f:
        json.dump(data, f)

# ============ إرسال الدرس اليومي ============
async def send_lesson(context: ContextTypes.DEFAULT_TYPE):
    progress = load_progress()
    current_day = progress["current_day"]
    
    if current_day > len(ML_PLAN):
        await context.bot.send_message(
            chat_id=GROUP_CHAT_ID,
            text="🎉 **مبروك! أكملت جميع دروس الخطة (60 يوم)**\n\n"
                 "📚 **ملخص ما تعلمته:**\n"
                 "✅ أساسيات تعلم الآلة النظرية (6 دروس)\n"
                 "✅ Data Preprocessing المتقدم (11 درس)\n"
                 "✅ Exploratory Data Analysis EDA (8 دروس)\n"
                 "✅ Feature Engineering & Selection (11 درس)\n"
                 "✅ خوارزميات تعلم الآلة الكلاسيكية (12 درس)\n"
                 "✅ التعلم العميق و NLP (9 دروس)\n"
                 "✅ نشر النماذج ومشروع ختامي (3 دروس)\n\n"
                 "🚀 أنت الآن جاهز لسوق العمل!"
        )
        return
    
    topic = ML_PLAN[current_day]
    
    try:
        prompt = f"""أنت خبير تعلم آلة ومدرس أكاديمي متميز. اشرح الموضوع التالي شرحاً وافياً ومفصلاً باللغة العربية.

الموضوع (اليوم {current_day}/60): {topic}

**المطلوب في شرحك:**

📌 **عنوان الدرس**

📖 **الشرح النظري** (شرح مفصل وشامل - على الأقل 20-30 جملة):
- عرّف الموضوع بالتفصيل
- اشرح WHY (لماذا نحتاجه؟)
- اشرح HOW (كيف يعمل؟)
- اشرح WHEN (متى نستخدمه؟)
- اذكر العيوب والمميزات
- اذكر العلاقة مع مواضيع أخرى في تعلم الآلة

💻 **مثال عملي** (كود بايثون كامل مع شرح كل سطر):
- استخدم مكتبات sklearn, pandas, numpy
- اكتب الكود كاملاً مع import
- علّق على كل سطر مهم بالعربية
- وضح المخرجات المتوقعة

⚠️ **أخطاء شائعة** (3-5 أخطاء مع شرحها):
- اذكر الخطأ
- اشرح ليه يحدث
- وضح كيف نتجنبه

✅ **ملخص وأهم النقاط** (5-7 نقاط)

📚 **مصادر للمزيد من التعلم**

⚠️ مهم: الشرح كامل بالعربية. استخدم emojis مناسبة. اجعل الشرح مناسباً للمبتدئين لكن عميق وشامل."""

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "أنت خبير تعلم آلة وأستاذ أكاديمي. تقدم شروحات مفصلة واحترافية بالعربية. شرحك عميق وشامل."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=4000
        )
        
        lesson_text = response.choices[0].message.content
        
        # تقسيم الرسالة إذا كانت طويلة
        if len(lesson_text) > 4000:
            parts = []
            current_part = ""
            for line in lesson_text.split('\n'):
                if len(current_part) + len(line) > 3800:
                    parts.append(current_part)
                    current_part = line + '\n'
                else:
                    current_part += line + '\n'
            if current_part:
                parts.append(current_part)
            
            for i, part in enumerate(parts):
                header = f"🎯 **اليوم {current_day}/60** - الجزء {i+1}/{len(parts)}\n\n" if i == 0 else f"تابع الجزء {i+1}/{len(parts)}...\n\n"
                await context.bot.send_message(
                    chat_id=GROUP_CHAT_ID,
                    text=header + part
                )
        else:
            await context.bot.send_message(
                chat_id=GROUP_CHAT_ID,
                text=f"🎯 **اليوم {current_day}/60 - خطة تعلم الآلة**\n\n{lesson_text}\n\n"
                     f"📅 الدرس القادم غداً إن شاء الله\n"
                     f"💪 استمر بالتقدم! | استخدم /progress لمشاهدة تقدمك"
            )
        
        # تحديث التقدم
        progress["current_day"] = current_day + 1
        progress["last_sent"] = datetime.now().strftime("%Y-%m-%d")
        progress.setdefault("completed_topics", []).append(ML_PLAN[current_day].split(":")[0])
        save_progress(progress)
        
        print(f"✅ تم إرسال درس اليوم {current_day}")
        
    except Exception as e:
        print(f"❌ خطأ في إرسال الدرس: {e}")


# ============ الرد على الأسئلة ============
async def reply(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = update.message.text
    
    if len(msg) < 5 or update.message.from_user.is_bot:
        return
    
    try:
        check = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{
                "role": "system",
                "content": "حدد إذا هذا سؤال عن تعلم الآلة. رد بـ نعم أو لا فقط."
            }, {
                "role": "user",
                "content": msg
            }],
            temperature=0,
            max_tokens=3
        )
        
        if "نعم" not in check.choices[0].message.content:
            return
        
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{
                "role": "system",
                "content": "انت خبير تعلم آلة. اجب بالعربية بوضوح."
            }, {
                "role": "user",
                "content": msg
            }],
            temperature=0.7,
            max_tokens=1500
        )
        
        await update.message.reply_text(response.choices[0].message.content)
        
    except Exception as e:
        print(f"خطأ في الرد: {e}")

# ============ أوامر ============
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "بوت تعلم الآلة\n"
        "/lesson - درس اليوم\n"
        "/progress - التقدم"
    )

async def lesson_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await send_lesson(context)

async def progress_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    p = load_progress()
    await update.message.reply_text(f"التقدم: {p['day'] - 1}/{len(ML_PLAN)}")

# ============ تشغيل ============
def main():
    app = Application.builder().token(TELEGRAM_TOKEN).build()
    
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("lesson", lesson_cmd))
    app.add_handler(CommandHandler("progress", progress_cmd))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, reply))
    
    # جدولة يومية - غير الوقت من هنا
    app.job_queue.run_daily(
        send_lesson,
        time=time(hour=9, minute=0),
        days=(0, 1, 2, 3, 4, 5, 6)
    )
    
    print("البوت شغال...")
    app.run_polling()

if __name__ == "__main__":
    main()