import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
sns.set(style="whitegrid")

#Data set collection
data = pd.read_csv("dataset.csv")
data = data.dropna()   #Data cleaning

print("Data Loaded Successfully!")
print("Shape:", data.shape)     #Data inspection
print("Columns:", list(data.columns))     #Data inspection
#----------------------------------------------------------------------------------
#Data preprocessing
for col in ['age', 'bmi', 'cholesterol', 'length_of_stay', 'medication_count']:
    data[col] = pd.to_numeric(data[col], errors='coerce')
#---------------------------------------------------------------------------------
#Data visualisation:-

# Age distribution
sns.histplot(data['age'], bins=10, kde=True, color='skyblue')
plt.title("Age Distribution of Patients")
plt.xlabel("Age")
plt.ylabel("Count")
plt.show()

# Gender distribution
sns.countplot(x='gender', data=data, palette='pastel')
plt.title("Gender Distribution")
plt.show()


# Cholesterol vs BMI
sns.scatterplot(x='bmi', y='cholesterol', hue='diabetes', data=data, palette='coolwarm', s=80)
plt.title("Cholesterol vs BMI (by Diabetes)")
plt.show()

# BMI by Diabetes (Boxplot)
sns.boxplot(x='diabetes', y='bmi', data=data, palette='Set2', width=0.5)
sns.stripplot(x='diabetes', y='bmi', data=data, color='black', size=5, alpha=0.6)
plt.title("BMI Distribution by Diabetes Status")
plt.show()


# Length of stay
sns.histplot(data['length_of_stay'], kde=True, color='orange')
plt.title("Length of Stay Distribution")
plt.xlabel("Days")
plt.ylabel("Count")
plt.show()

# Discharge destinations
sns.countplot(y='discharge_destination', data=data, palette='viridis')
plt.title("Discharge Destination Distribution")
plt.xlabel("Count")
plt.ylabel("Discharge Destination")
plt.show()


# Readmission pie chart
data['readmitted_30_days'].value_counts().plot.pie(
    autopct='%1.1f%%', colors=['#8fd9b6', '#ffb6b9'], startangle=90)
plt.title("Readmission within 30 Days")
plt.ylabel("")
plt.show()

# Boxplots for key numeric features by readmission
factors = ['age', 'bmi', 'cholesterol', 'length_of_stay']

for col in factors:
    plt.figure(figsize=(7,5))
    sns.boxplot(x='readmitted_30_days', y=col, data=data, palette='Set2', width=0.5)
    sns.stripplot(x='readmitted_30_days', y=col, data=data, color='black', size=5, alpha=0.6)
    plt.title(f'{col.capitalize()} Distribution by Readmission Status')
    plt.xlabel('Readmitted within 30 Days')
    plt.ylabel(col.capitalize())
    plt.show()
#-------------------------------------------------
#Data preprocessing:-

# Convert Yes/No columns to numeric
convert = {'Yes': 1, 'No': 0}
for col in ['diabetes', 'hypertension', 'readmitted_30_days']:
    data[col] = data[col].map(convert)

numeric = data.select_dtypes(include='number')
#------------------------------------------------------------
sns.heatmap(numeric.corr(), annot=True, cmap='Blues', fmt=".2f")
plt.title("Correlation Heatmap of Health Factors")
plt.show()
#------------------------------------------------------------------------------------------------
#Analysis & insight Extraction:-

print("\n" + "="*45)
print("📊 SUMMARY REPORT")
print("="*45)

readmit_rate = data['readmitted_30_days'].mean() * 100
print(f"🔹 Readmission Rate: {readmit_rate:.1f}%")
print(f"🔹 Average Age: {data['age'].mean():.1f}")
print(f"🔹 Average BMI: {data['bmi'].mean():.1f}")
print(f"🔹 Average Cholesterol: {data['cholesterol'].mean():.1f}")
print(f"🔹 Average Length of Stay: {data['length_of_stay'].mean():.1f} days")

print("\n🔹 Average BMI by Diabetes Status:")
print(data.groupby('diabetes')['bmi'].mean())

print("\n🔹 Average Length of Stay by Hypertension:")
print(data.groupby('hypertension')['length_of_stay'].mean())

print("="*45)
print("✅ Analysis Complete – Visuals & Insights Ready!")
print("="*45)
