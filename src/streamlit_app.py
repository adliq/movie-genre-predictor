# Streamlit app for predicting movie genres from plot descriptions using a trained distilbert model.

#Run with python -m streamlit run src/streamlit_app.py


import streamlit as st
 
from predictor import predict_genres # get the predict_genres function from predictor.py to use in the app





st.set_page_config(page_title="Movie Genre Predictor")
st.title("Movie Genre Predictor")

with st.form("plot_form"):
    plot = st.text_area("Movie plot", height=200, placeholder="Paste a plot description")
    submitted = st.form_submit_button("Predict genres", type="primary")

if submitted:
    plot = plot.strip()
    if not plot:
        st.warning("Enter a plot description.") # if input is empty, show a warning message
        st.stop()

    try:
        with st.spinner("Predicting genres…"):
            
            predictions = predict_genres(plot) # call the predictor
    except (OSError, ValueError):
        st.error(
            "Could not load the saved model. Check that "
            "outputs/distilbert_10epoch_best contains the checkpoint, tokenizer, "
            "and metrics.json."
        )
        st.stop()

    st.subheader("Predicted genres")

    if predictions: # display the predicted genres and their scores in a table if there are any predictions
        st.table({
            "Genre": [genre for genre, _ in predictions],
            "Model score": [f"{score:.3f}" for _, score in predictions],
        })
    else:
        st.info("No genres met the score cutoff.")
