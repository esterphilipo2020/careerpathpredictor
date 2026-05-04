# 📚 Import Libraries
import pandas as pd
import numpy as np
import streamlit as st
import pickle
import plotly.graph_objects as go
from sklearn.metrics import accuracy_score, classification_report

# 🛠️ Page Setup
st.set_page_config(page_title="Career Path Prediction", page_icon="🧭", layout="centered")

# 💾 Load trained model
with open("best_model.pkl", "rb") as pickleFile:
    regressor = pickle.load(pickleFile)

# 📊 Load and Preprocess Dataset
df = pd.read_csv('./data/careerdata.csv')
df['workshops'] = df['workshops'].replace(['testing'], 'Testing')

# Binary encoding
binary_cols = ["self-learning capability?", "Extra-courses did", "Taken inputs from seniors or elders",
               "worked in teams ever?", "Introvert"]
for col in binary_cols:
    df[col] = df[col].replace({"yes": 1, "no": 0})

# Ordinal encoding
ordinal_cols = ["reading and writing skills", "memory capability score"]
ordinal_map = {"poor": 0, "medium": 1, "excellent": 2}
for col in ordinal_cols:
    df[col] = df[col].replace(ordinal_map)

# Category encoding
category_cols = ['certifications', 'workshops', 'Interested subjects', 'interested career area ',
                 'Type of company want to settle in?', 'Interested Type of Books']
for col in category_cols:
    df[col] = df[col].astype('category')
    df[col + '_code'] = df[col].cat.codes

# Dummy encoding
df = pd.get_dummies(df, columns=["Management or Technical", "hard/smart worker"],
                    prefix=["A", "B"])

# Mapping Dictionaries
C = dict(zip(df['certifications'], df['certifications_code']))
W = dict(zip(df['workshops'], df['workshops_code']))
ISC = dict(zip(df['Interested subjects'], df['Interested subjects_code']))
ICA = dict(zip(df['interested career area '], df['interested career area _code']))
TOCO = dict(zip(df['Type of company want to settle in?'], df['Type of company want to settle in?_code']))
IB = dict(zip(df['Interested Type of Books'], df['Interested Type of Books_code']))
Range_dict = ordinal_map


# 🔍 Feature Order (matches training)
FEATURE_COLUMNS = [
    'Logical quotient rating', 'coding skills rating', 'hackathons', 'public speaking points',
    'self-learning capability?', 'Extra-courses did', 'Taken inputs from seniors or elders',
    'worked in teams ever?', 'Introvert', 'reading and writing skills', 'memory capability score',
    'B_hard worker', 'B_smart worker', 'A_Management', 'A_Technical',
    'Interested subjects_code', 'Interested Type of Books_code', 'certifications_code',
    'workshops_code', 'Type of company want to settle in?_code', 'interested career area _code'
]


# 🔍 Input Encoding Function
def inputlist(Logical_quotient_rating, coding_skills_rating, hackathons, public_speaking_points,
              self_learning_capability, Extra_courses_did, Taken_inputs_from_seniors_or_elders,
              worked_in_teams_ever, Introvert, reading_and_writing_skills, memory_capability_score,
              smart_or_hard_work, Management_or_Techinical, Interested_subjects, Interested_Type_of_Books,
              certifications, workshops, Type_of_company_want_to_settle_in, interested_career_area):

    numerical_inputs = [Logical_quotient_rating, coding_skills_rating, hackathons, public_speaking_points]
    encoded_inputs = []

    binary_map = {'Yes': 1, 'No': 0}
    encoded_inputs += [binary_map[self_learning_capability], binary_map[Extra_courses_did],
                       binary_map[Taken_inputs_from_seniors_or_elders], binary_map[worked_in_teams_ever],
                       binary_map[Introvert]]

    encoded_inputs.append(Range_dict[reading_and_writing_skills])
    encoded_inputs.append(Range_dict[memory_capability_score])

    encoded_inputs += [0, 1] if smart_or_hard_work == 'Smart worker' else [1, 0]
    encoded_inputs += [1, 0] if Management_or_Techinical == 'Management' else [0, 1]

    encoded_inputs += [ISC[Interested_subjects], IB[Interested_Type_of_Books], C[certifications],
                       W[workshops], TOCO[Type_of_company_want_to_settle_in], ICA[interested_career_area]]

    features = numerical_inputs + encoded_inputs
    prediction = regressor.predict([features])
    return prediction[0], features, numerical_inputs


@st.cache_data
def get_evaluation_metrics(dataframe: pd.DataFrame):
    X = dataframe[FEATURE_COLUMNS]
    y_true = dataframe['Suggested Job Role']
    y_pred = regressor.predict(X)

    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)

    metrics = {
        'Accuracy': accuracy,
        'Macro Precision': report['macro avg']['precision'],
        'Macro Recall': report['macro avg']['recall'],
        'Macro F1': report['macro avg']['f1-score'],
        'Weighted F1': report['weighted avg']['f1-score']
    }
    return metrics


# 🌐 Translation Support
def translate(text, lang="en"):
    translations = {
        "Suggested Career Path:": {
            "en": "Suggested Career Path:",
            "sw": "Njia Iliyopendekezwa ya Kazi:"
        },
        "This career path suits your interests and skills. Consider exploring related opportunities.": {
            "en": "This career path suits your interests and skills. Consider exploring related opportunities.",
            "sw": "Njia hii ya kazi inalingana na maslahi na ujuzi wako. Fikiria kuchunguza fursa zinazohusiana."
        },
        "Download Result": {
            "en": "Download Result",
            "sw": "Pakua Matokeo"
        }
    }
    return translations.get(text, {}).get(lang, text)


# 🚀 Main Streamlit App
def main():
    st.markdown("""
        <div style="text-align:center; text-shadow: 1px 1px 2px #888;">
            <h1 style="color:#6a1b9a;">Career Path Predictor</h1>
            <p>Select the options that describe your personality, interests, and skills.</p>
        </div>
    """, unsafe_allow_html=True)

    lang = st.selectbox("Select Language", ['English', 'Swahili'])
    lang_code = "en" if lang == "English" else "sw"

    st.subheader("Cognitive and Communication Skills")
    col1, col2 = st.columns(2)
    with col1:
        Logical_quotient_rating = st.slider('Logical Quotient', 0, 10, 5)
        hackathons = st.slider(' Hackathons Participated', 0, 10, 2)
    with col2:
        coding_skills_rating = st.slider('Coding Skills', 0, 10, 5)
        public_speaking_points = st.slider('Public Speaking', 0, 10, 5)

    st.subheader("Personality Traits")
    col3, col4 = st.columns(2)
    with col3:
        self_learning_capability = st.selectbox('Self-Learning Capability', ('Yes', 'No'))
        Taken_inputs_from_seniors_or_elders = st.selectbox('Took Advice from Seniors?', ('Yes', 'No'))
        Introvert = st.selectbox('Are You Introverted?', ('Yes', 'No'))
    with col4:
        Extra_courses_did = st.selectbox('Took Extra Courses?', ('Yes', 'No'))
        worked_in_teams_ever = st.selectbox(' Teamwork Experience?', ('Yes', 'No'))

    st.subheader("Cognitive Abilities")
    col5, col6 = st.columns(2)
    with col5:
        reading_and_writing_skills = st.selectbox('Reading & Writing Skills', ('poor', 'medium', 'excellent'))
    with col6:
        memory_capability_score = st.selectbox('Memory Capability', ('poor', 'medium', 'excellent'))

    st.subheader("Work Style & Role Preference")
    col7, col8 = st.columns(2)
    with col7:
        smart_or_hard_work = st.selectbox(' Work Style', ['Smart worker', 'Hard Worker'])
    with col8:
        Management_or_Techinical = st.selectbox('Preferred Role', ['Management', 'Technical'])

    with st.expander("Academic & Career Interests"):
        Interested_subjects = st.selectbox('Interested Subject', list(ISC.keys()))
        Interested_Type_of_Books = st.selectbox('Favorite Book Type', list(IB.keys()))
        certifications = st.selectbox('Certifications', list(C.keys()))
        workshops = st.selectbox('Workshops Attended', list(W.keys()))
        Type_of_company_want_to_settle_in = st.selectbox('Preferred Company Type', list(TOCO.keys()))
        interested_career_area = st.selectbox('Career Area of Interest', list(ICA.keys()))

    if st.button("Predict Career Path"):
        output, features, user_scores = inputlist(
            Logical_quotient_rating, coding_skills_rating, hackathons, public_speaking_points,
            self_learning_capability, Extra_courses_did, Taken_inputs_from_seniors_or_elders,
            worked_in_teams_ever, Introvert, reading_and_writing_skills, memory_capability_score,
            smart_or_hard_work, Management_or_Techinical, Interested_subjects,
            Interested_Type_of_Books, certifications, workshops,
            Type_of_company_want_to_settle_in, interested_career_area
        )

        # Result Box
        st.markdown(f"""
        <div style="padding: 1rem; background-color: #e0f7fa; border-left: 6px solid #00796b; border-radius: 8px;">
            <h4 style="color:#00796b;">{translate('Suggested Career Path:', lang_code)}</h4>
            <h2 style="color:#004d40;">{output}</h2>
        </div>
        """, unsafe_allow_html=True)

        # Explanation
        st.info(translate(
            "This career path suits your interests and skills. Consider exploring related opportunities.",
            lang_code
        ))

        # Horizontal Bar Chart
        st.markdown("### Your Skill Scores (Bar Chart)")
        categories = ['Logical Quotient', 'Coding Skills', 'Hackathons', 'Public Speaking']
        fig_bar = go.Figure(go.Bar(
            x=user_scores,
            y=categories,
            orientation='h',
            marker=dict(color='mediumseagreen')
        ))
        fig_bar.update_layout(height=350)
        st.plotly_chart(fig_bar, use_container_width=True)

        # Radar Chart
        st.markdown("### Skill Radar Chart")
        radar_fig = go.Figure(data=go.Scatterpolar(
            r=user_scores + [user_scores[0]],
            theta=categories + [categories[0]],
            fill='toself',
            line=dict(color='royalblue')
        ))
        radar_fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 10])))
        st.plotly_chart(radar_fig, use_container_width=True)

        # Pie Chart
        st.markdown("### Skill Distribution (Pie Chart)")
        pie_fig = go.Figure(data=[go.Pie(
            labels=categories,
            values=user_scores,
            hole=0.3,
            marker=dict(colors=['#636EFA', '#EF553B', '#00CC96', '#AB63FA'])
        )])
        pie_fig.update_layout(height=400)
        st.plotly_chart(pie_fig, use_container_width=True)

        # Save to File
        result_text = f"""Career Path Prediction Result

Suggested Career Path: {output}

Explanation:
This career path suits your interests and skills.
Consider exploring opportunities in this area.
"""

        st.download_button(label=translate("Download Result", lang_code),
                           data=result_text,
                           file_name="career_path_result.txt",
                           mime="text/plain")

    with st.expander("Model Evaluation Metrics"):
        metrics = get_evaluation_metrics(df)
        metrics_df = pd.DataFrame([
            {"Metric": name, "Value": f"{value:.4f}"}
            for name, value in metrics.items()
        ])
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
