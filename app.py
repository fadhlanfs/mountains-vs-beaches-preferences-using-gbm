import streamlit as st
from ml_app import run_ml_app

def main():
    menu = ["Home", "Machine Learning"]
    choice = st.sidebar.selectbox("Menu", menu)

    if choice == "Home":
        st.title("Welcome to the Mountains vs Beaches Classifier App")
        st.write("Use the sidebar to navigate to the Machine Learning section for predictions.")
    elif choice == "Machine Learning":
        st.title("Are you a Mountains or Beaches Person? 🏔️🏖️")
        run_ml_app()


if __name__ == "__main__":
    main()
# To run this app, use the command: streamlit run app.py
