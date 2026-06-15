import os
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate

# Load API Key
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY2")

# LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=api_key,
    temperature=0.7
)

# Restaurant Name Chain
name_prompt = PromptTemplate(
    input_variables=["cuisine"],
    template="Suggest one fancy restaurant name for {cuisine} cuisine. Return only the restaurant name."
)

name_chain = name_prompt | llm

# Menu Chain
menu_prompt = PromptTemplate(
    input_variables=["restaurant_name"],
    template="""
    Suggest 5 menu items for a restaurant named {restaurant_name}.

    Return only the menu items.
    One item per line.
    """
)

menu_chain = menu_prompt | llm


# Functions
def generate_restaurant_name(cuisine):
    response = name_chain.invoke({"cuisine": cuisine})
    return response.content.strip()


def generate_menu_items(restaurant_name):
    response = menu_chain.invoke(
        {"restaurant_name": restaurant_name}
    )
    return response.content.strip().split("\n")


# Streamlit UI
st.title("🍽️ Restaurant Name Generator")

st.sidebar.header("Input Parameters")

cuisine = st.sidebar.selectbox(
    "Select Cuisine",
    [
        "Italian",
        "Pakistani",
        "Chinese",
        "Mexican",
        "Indian",
        "French"
    ]
)

if st.sidebar.button("Generate"):
    
    restaurant_name = generate_restaurant_name(cuisine)

    st.subheader("🏪 Restaurant Name")
    st.write(restaurant_name)

    menu_items = generate_menu_items(restaurant_name)

    st.subheader("📋 Menu Items")

    for item in menu_items:
        if item.strip():
            st.write(f"• {item.strip()}")