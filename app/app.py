"""Frame: a little less scrolling, a lot more cinema."""

import base64
import html
import re
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT.parent))

from src.predict import (  # noqa: E402
    because_you_liked,
    load_model,
    movie_details,
    popular_movies,
    top_picks,
)

st.set_page_config(page_title="Frame — Find your next favorite", page_icon="✳", layout="wide")
st.markdown(f"<style>{(ROOT / 'style.css').read_text()}</style>", unsafe_allow_html=True)
get_model = st.cache_resource(load_model)

# Editorial artwork for familiar classics. Every other film gets an intentional
# typographic cover, so browsing never depends on an external poster API.
POSTERS = {
    318: "9cqNxx0GxF0bflZmeSMuL5tnGzr.jpg",
    356: "arw2vcBveWOVZr6pxd9XTd1TdQa.jpg",
    296: "d5iIlFn5s0ImszYzBPb8JPIfbXD.jpg",
    593: "uS9m8OBk1A8eM9I042bx8XXpqAq.jpg",
    2571: "f89U3ADr1oiB1s9GkdPOEpXUk5H.jpg",
    260: "6FfCtAuVAW8XJjZ7eWeLibRLWTw.jpg",
    480: "oU7Oq2kFAAlGqbU4VoAE36g4hoI.jpg",
    110: "or1gBugydmjToAEq7OZY0owwFk.jpg",
    589: "5M0j0B18abtBI5gi2RhfjjurTqb.jpg",
    527: "sF1U4EUQS8YHUYjNl3pMGNIQyr0.jpg",
    1: "uXDfjJbdP4ijW5hWSBrPrlKpxab.jpg",
    858: "3bhkrj58Vtu7enYsRolD1fZdja1.jpg",
    2959: "pB8BM7pdSp6B6Ih7QZ4DrQ3PmJK.jpg",
}


@st.cache_data
def get_movie_options():
    model = get_model()
    ids = popular_movies(model, n=len(model["movies"]))
    return {i: movie["title"] for i, movie in zip(ids, movie_details(model, ids))}


@st.cache_data
def artwork(filename):
    path = ROOT / "assets" / filename
    if path.is_file():
        return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode()
    return ""


@st.dialog("Your next favorite starts here")
def login():
    st.write("A name is all you need. Make yourself at home.")
    with st.form("login"):
        name = st.text_input("Your name", placeholder="What should we call you?", max_chars=40)
        st.caption("A session-only profile. No password, no email, no account created.")
        if st.form_submit_button("Let’s find a movie →", type="primary", use_container_width=True):
            if not name.strip():
                st.error("Please enter your name to continue.")
            else:
                st.session_state.viewer = name.strip()
                st.rerun()


@st.dialog("Good movies. Less guesswork.")
def how_it_works():
    st.markdown(
        "**01 · Tell us what you love**\n\n"
        "Search for a few favorites, or tap ‘More like this’ on a film.\n\n"
        "**02 · Connect the dots**\n\n"
        "We find patterns in real MovieLens audience ratings, not paid placements.\n\n"
        "**03 · Find your next favorite**\n\n"
        "Explore ten personal picks and see which favorites inspired them."
    )
    st.caption("This is a discovery tool, not a streaming service. Catalog data runs through 2018.")


def add_favorite(movie_id):
    st.session_state.favorites = list(dict.fromkeys([*st.session_state.favorites, movie_id]))
    st.session_state.genre = "All films"


def show_movies(model, movie_ids, section):
    movies = movie_details(model, movie_ids)
    for start in range(0, len(movies), 5):
        for column, index in zip(st.columns(5, gap="medium"), range(start, min(start + 5, len(movies)))):
            movie = movies[index]
            movie_id = movie_ids[index]
            match = re.match(r"^(.*?) \((\d{4})\)$", movie["title"])
            title, year = match.groups() if match else (movie["title"], "Cinema")
            title = html.escape(title)
            genres = html.escape(movie["genres"].replace("(no, genres, listed)", "Unclassified"))
            poster = artwork(POSTERS.get(movie_id, ""))
            cover = (
                f'<img src="{poster}" alt="{title} poster" loading="lazy">'
                if poster
                else f'<div class="type-cover color-{int(movie_id) % 5}"><span>FRAME COLLECTION</span><strong>{title}</strong><span>{year} · A NEW DISCOVERY</span></div>'
            )
            with column:
                st.markdown(
                    f'<article class="movie-card"><div class="poster">{cover}'
                    f'<span class="card-number">{index + 1:02}</span></div>'
                    f'<div class="movie-meta">{year} <span>·</span> {genres.split(", ")[0]}</div>'
                    f'<div class="movie-title" title="{title}">{title}</div>'
                    f'<div class="movie-genres">{genres}</div></article>',
                    unsafe_allow_html=True,
                )
                st.button(
                    "＋ More like this",
                    key=f"like_{section}_{movie_id}",
                    on_click=add_favorite,
                    args=(movie_id,),
                    use_container_width=True,
                )


model = get_model()
options = get_movie_options()
st.session_state.setdefault("favorites", [])
st.session_state.setdefault("viewer", "")
st.session_state.setdefault("genre", "All films")

with st.container(key="navigation"):
    brand, discover, about, profile = st.columns([6, 1.2, 1.6, 1.8], vertical_alignment="center")
    brand.markdown('<a class="brand" href="./" target="_self"><span>✳</span> frame<span class="brand-dot">.</span></a>', unsafe_allow_html=True)
    discover.markdown('<a class="nav-link active" href="#discover">Discover</a>', unsafe_allow_html=True)
    if about.button("How it works", use_container_width=True):
        how_it_works()
    if st.session_state.viewer:
        if profile.button("Sign out", help=f"Signed in as {st.session_state.viewer}", use_container_width=True):
            st.session_state.viewer = ""
            st.rerun()
    elif profile.button("Sign in  ↗", use_container_width=True):
        login()

with st.container(key="hero"):
    backdrop = artwork("hero.jpg")
    if backdrop:
        st.markdown(f'<style>.st-key-hero {{background-image:linear-gradient(90deg, #111713 2%, #111713eb 30%, #11171335 75%),url("{backdrop}");}}</style>', unsafe_allow_html=True)
    st.markdown(
        '<div class="eyebrow"><span class="live-dot"></span> FOR THE LOVE OF FILM</div>'
        '<h1>Less scrolling.<br>More <em>“that was good.”</em></h1>'
        '<p class="hero-copy">Great movies find their people.<br>Let’s find yours, one favorite at a time.</p>'
        '<a class="hero-cta" href="#discover">Find my next movie <span>↗</span></a>'
        '<div class="hero-note">A little taste. A little movie magic. Always free.</div>'
        '<div class="featured"><span>THE FRAME EDIT</span><strong>The Shawshank Redemption</strong><small>1994 &nbsp; / &nbsp; Drama &nbsp; / &nbsp; A story worth staying for.</small></div>',
        unsafe_allow_html=True,
    )

with st.container(key="trust"):
    st.markdown(
        '<div class="trust-strip"><span><b>9,700+</b> films to fall for</span>'
        '<span><b>100,000+</b> real audience ratings</span>'
        '<span><b>Your taste.</b> Not an algorithm’s agenda.</span>'
        '<span class="trust-end">HUMAN TASTE. SMART CONNECTIONS. <span>✳</span></span></div>',
        unsafe_allow_html=True,
    )

st.markdown('<div id="discover" class="section-kicker">YOUR NEXT GREAT WATCH</div>', unsafe_allow_html=True)
viewer = st.session_state.viewer
st.markdown(f'<h2 class="discovery-title">{html.escape(viewer) + ", what" if viewer else "What"} are you in the mood for?</h2>', unsafe_allow_html=True)
st.markdown('<p class="section-copy">Start with a few films you love. We’ll take it from there.</p>', unsafe_allow_html=True)

with st.container(key="picker"):
    selected = st.multiselect(
        "Movies you like",
        options=list(options),
        format_func=options.get,
        placeholder="Search your favorites — try The Matrix, Toy Story, The Godfather…",
        key="favorites",
    )
    st.caption(f"{len(selected)} favorites selected · Add more to fine-tune your picks" if selected else "No favorites yet? Explore the crowd-pleasers below, or search for a film you love.")

genre = st.pills("Explore by genre", ["All films", "Drama", "Comedy", "Thriller", "Sci-Fi", "Adventure", "Romance"], selection_mode="single", key="genre", label_visibility="collapsed")
similar = {movie: because_you_liked(model, movie, selected) for movie in selected}
personalized = selected and any(similar.values())
if selected and not personalized:
    st.info("Your picks have too few ratings to compare, so here are popular movies.")
heading, note = st.columns([3, 2], vertical_alignment="bottom")
heading.subheader("Top picks for you" if personalized else "Popular movies")
note.markdown(f'<div class="list-note">{"Inspired by your favorites" if personalized else "The crowd has good taste"} &nbsp; ↘</div>', unsafe_allow_html=True)

ids = top_picks(model, selected, n=200 if genre and genre != "All films" else 10) if selected else popular_movies(model, n=200 if genre and genre != "All films" else 10)
if genre and genre != "All films":
    ids = [i for i, movie in zip(ids, movie_details(model, ids)) if genre in movie["genres"].split(", ")][:10]
if ids:
    show_movies(model, ids, "main")
else:
    st.info("No matches in this genre yet. Try All films or add a different favorite.")

with_results = [movie for movie in selected if similar[movie]]
for movie in with_results[-3:]:
    st.subheader(f"Because you liked {options[movie]}")
    show_movies(model, similar[movie], str(movie))

st.markdown(
    '<footer><div class="footer-brand">✳ frame.</div><div>A good night starts with a great movie.</div>'
    '<small>Powered by MovieLens · GroupLens (Harper & Konstan, 2015). Ratings collected through 2018.<br>'
    'An independent discovery project. Not a streaming service.</small></footer>',
    unsafe_allow_html=True,
)
