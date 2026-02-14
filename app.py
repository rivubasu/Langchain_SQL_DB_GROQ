import streamlit as st
from pathlib import Path
from langchain_community.agent_toolkits.sql.base import create_sql_agent
from langchain_community.utilities.sql_database import SQLDatabase
from langchain_community.callbacks.streamlit import StreamlitCallbackHandler
from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit
from sqlalchemy import create_engine
import sqlite3
from langchain_groq import ChatGroq
from urllib.parse import quote_plus
from sqlalchemy import text



st.set_page_config(page_title="LangChain: Chat with SQL DB", page_icon="🦜")
st.title("🦜 LangChain: Chat with SQL DB")

LOCALDB = "USE_LOCALDB"
MYSQL = "USE_MYSQL"

radio_opt = [
    "Use SQLLite 3 Database- Student.db",
    "Connect to your MySQL Database"
]

selected_opt = st.sidebar.radio(
    label="Choose the DB which you want to chat",
    options=radio_opt
)

# =========================
# DB Inputs
# =========================
if radio_opt.index(selected_opt) == 1:
    db_uri = MYSQL
    mysql_host = st.sidebar.text_input("MySQL Host", value="localhost")
    mysql_port = st.sidebar.text_input("MySQL Port", value="3306")
    mysql_user = st.sidebar.text_input("MySQL User", value="root")
    mysql_password = st.sidebar.text_input("MySQL Password", type="password")
    mysql_db = st.sidebar.text_input("MySQL Database")
else:
    db_uri = LOCALDB

api_key = st.sidebar.text_input("Groq API Key", type="password")

if not api_key:
    st.info("Please add the Groq API key to start chatting")

llm = None
toolkit = None
agent = None

# =========================
# Init LLM
# =========================
if api_key:
    llm = ChatGroq(
        groq_api_key=api_key,
        model_name="llama-3.3-70b-versatile",
        streaming=True
    )

# ======================================================
# Caching MySQL caused stale / broken connections
# ======================================================
# @st.cache_resource(ttl="2h")
# def configure_db(db_uri, ...):
#     ...

# ======================================================
# Cache ONLY SQLite (safe & static)
# ======================================================
@st.cache_resource(ttl="2h")
def configure_sqlite():
    dbfilepath = (Path(__file__).parent / "student.db").absolute()
    creator = lambda: sqlite3.connect(
        f"file:{dbfilepath}?mode=ro", uri=True
    )
    return SQLDatabase(create_engine("sqlite:///", creator=creator))

# ======================================================
# MySQL WITHOUT cache + live connection test
# ======================================================
def configure_mysql(mysql_host, mysql_port, mysql_user, mysql_password, mysql_db):
    if not all([mysql_host, mysql_port, mysql_user, mysql_password, mysql_db]):
        st.warning("Waiting for MySQL connection details...")
        return None

    # =========================
    # Encode password (because it contains '@')
    # =========================
    encoded_password = quote_plus(mysql_password)

    # SAFE MySQL URL
    connection_url = (
        f"mysql+mysqlconnector://{mysql_user}:{encoded_password}"
        f"@{mysql_host}:{mysql_port}/{mysql_db}"
    )

    # 🔎 DEBUG (password hidden)
    # st.code(
    #     connection_url.replace(encoded_password, "****"),
    #     language="text"
    # )

    try:
        engine = create_engine(connection_url)

        # ✅ Force real connection
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))

        st.success("MySQL connected successfully")
        return SQLDatabase(engine)

    except Exception as e:
        st.error("MySQL connection failed")
        st.exception(e)
        return None


# =========================
# DB Initialization
# =========================
db = None

if db_uri == LOCALDB:
    db = configure_sqlite()

elif db_uri == MYSQL:
    db = configure_mysql(
        mysql_host,
        mysql_port,
        mysql_user,
        mysql_password,
        mysql_db
    )

# ======================================================
# Create agent ONLY when both LLM & DB exist
# ======================================================
if llm and db:
    toolkit = SQLDatabaseToolkit(db=db, llm=llm)

    agent = create_sql_agent(
        llm=llm,
        toolkit=toolkit,
        verbose=True
    )

# =========================
# Chat History
# =========================
if "messages" not in st.session_state or st.sidebar.button("Clear message history"):
    st.session_state["messages"] = [
        {"role": "assistant", "content": "How can I help you?"}
    ]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# ======================================================
# Disable input until agent is ready
# ======================================================
user_query = st.chat_input(
    "Ask anything from the database",
    disabled=agent is None
)

# =========================
# Execute Query
# =========================
if user_query and agent:
    st.session_state.messages.append(
        {"role": "user", "content": user_query}
    )
    st.chat_message("user").write(user_query)

    with st.chat_message("assistant"):
        streamlit_callback = StreamlitCallbackHandler(st.container())
        response = agent.run(
            user_query,
            callbacks=[streamlit_callback]
        )
        st.session_state.messages.append(
            {"role": "assistant", "content": response}
        )
        st.write(response)
