"""Frame: a little less scrolling, a lot more cinema.

The look is an editorial "film programme": ink on paper, Libre Bodoni headlines,
Public Sans text and one pink accent. All recommendation logic lives in src/.
"""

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
from src.posters import load_posters, poster_url  # noqa: E402

st.set_page_config(page_title="Frame — Find your next favorite", page_icon=":material/movie:", layout="wide")
st.markdown(f"<style>{(ROOT / 'style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
get_model = st.cache_resource(load_model)

# Lucide icons (MIT), inlined as SVG so no emoji stand in for UI icons.
# They are decorative (always next to visible text), so hidden from screen readers.
_ICON_PATHS = {
    "arrow": '<path d="M5 12h14"/><path d="m12 5 7 7-7 7"/>',
    "arrow-down": '<path d="M12 5v14"/><path d="m19 12-7 7-7-7"/>',
}


def icon(name):
    return (
        '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{_ICON_PATHS[name]}</svg>'
    )


# Artwork for familiar classics. Every other film gets a typographic cover,
# so browsing never depends on an external poster API.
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
def tmdb_posters():
    """{movieId: TMDB poster path}, made by src/posters.py. Empty if not made yet."""
    return load_posters()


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
        if st.form_submit_button("Let’s find a movie", type="primary", icon=":material/arrow_forward:", use_container_width=True):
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


def section_label(number, text, anchor=""):
    """A numbered editorial section label, e.g. "02 — Top picks"."""
    anchor = f' id="{anchor}"' if anchor else ""
    st.markdown(f'<div class="section-label"{anchor}><span>{number}</span>{text}</div>', unsafe_allow_html=True)


def show_movies(model, movie_ids, section):
    movies = movie_details(model, movie_ids)
    for start in range(0, len(movies), 5):
        for column, index in zip(st.columns(5, gap="medium"), range(start, min(start + 5, len(movies)))):
            movie = movies[index]
            movie_id = movie_ids[index]
            match = re.match(r"^(.*?) \((\d{4})\)$", movie["title"])
            title, year = match.groups() if match else (movie["title"], "Undated")
            title = html.escape(title)
            genres = html.escape(movie["genres"].replace("(no, genres, listed)", "Unclassified")) or "Unclassified"
            main_genre = genres.split(", ")[0]
            # Local artwork first (works offline), then the TMDB poster. The typographic
            # cover is always drawn underneath, so a missing or failed image shows it
            # instead of a broken-image icon.
            poster = artwork(POSTERS.get(movie_id, "")) or poster_url(tmdb_posters().get(movie_id))
            cover = (
                f'<div class="type-cover tone-{int(movie_id) % 4}" aria-hidden="true">'
                f'<span class="tc-top">frame. collection</span><strong>{title}</strong>'
                f'<span class="tc-bottom">{year} · {main_genre}</span></div>'
            )
            if poster:
                cover += f'<div class="poster-img" style="background-image:url(\'{poster}\')"></div>'
            label = f"Poster for {title}" if poster else f"Cover for {title}"
            cover = f'<div class="poster-art" role="img" aria-label="{label}">{cover}</div>'
            with column:
                st.markdown(
                    f'<article class="movie-card"><div class="poster">{cover}</div>'
                    f'<div class="card-body"><span class="rank">{index + 1:02}</span>'
                    f'<div class="card-text"><div class="movie-genre">{main_genre}</div>'
                    f'<div class="movie-title" title="{title} ({year})">{title}</div>'
                    f'<div class="movie-meta">{year} · {genres}</div></div></div></article>',
                    unsafe_allow_html=True,
                )
                st.button(
                    "More like this",
                    icon=":material/add:",
                    key=f"like_{section}_{movie_id}",
                    on_click=add_favorite,
                    args=(movie_id,),
                    help=f"Add {html.unescape(title)} to your favorites",
                    use_container_width=True,
                )


model = get_model()
options = get_movie_options()
st.session_state.setdefault("favorites", [])
st.session_state.setdefault("viewer", "")
st.session_state.setdefault("genre", "All films")

# ---------- Masthead ----------
with st.container(key="navigation"):
    brand, discover, about, profile = st.columns([6, 1.2, 1.7, 1.6], vertical_alignment="center")
    brand.markdown(
        '<a class="brand" href="./" target="_self" aria-label="Frame, home">frame<span class="brand-dot">.</span></a>'
        '<span class="brand-tag">A film discovery journal</span>',
        unsafe_allow_html=True,
    )
    discover.markdown('<a class="nav-link" href="#discover">Discover</a>', unsafe_allow_html=True)
    if about.button("How it works", use_container_width=True):
        how_it_works()
    if st.session_state.viewer:
        if profile.button("Sign out", help=f"Signed in as {st.session_state.viewer}", use_container_width=True):
            st.session_state.viewer = ""
            st.rerun()
    elif profile.button("Sign in", icon=":material/login:", use_container_width=True):
        login()

# ---------- Hero: headline left, framed still right ----------
with st.container(key="hero"):
    still = artwork("hero.jpg")
    figure = (
        f'<figure class="hero-figure"><img src="{still}" alt="A still from The Shawshank Redemption: Andy and Red play checkers on a bench in the prison yard">'
        '<figcaption><b>The Frame edit</b> The Shawshank Redemption, 1994. One of the most-rated films in our collection.</figcaption></figure>'
        if still else ""
    )
    st.markdown(
        '<div class="hero-grid"><div class="hero-text">'
        '<div class="kicker">Issue 2018 · For the love of film</div>'
        '<h1>Less scrolling.<br>More <em>“that was&nbsp;good.”</em></h1>'
        '<p class="hero-copy">Tell us a few films you love. We’ll find ten more, chosen from the ratings of real audiences, and show you why.</p>'
        f'<div class="hero-actions"><a class="btn-ink" href="#discover">Find my next movie {icon("arrow")}</a>'
        f'<a class="btn-line" href="#discover">Browse popular {icon("arrow-down")}</a></div>'
        f'</div>{figure}</div>',
        unsafe_allow_html=True,
    )

# ---------- By the numbers ----------
st.markdown(
    '<div class="numbers" role="list">'
    '<div class="num" role="listitem"><b>9,742</b><span>films in the collection</span></div>'
    '<div class="num" role="listitem"><b>100,836</b><span>ratings from real audiences</span></div>'
    '<div class="num" role="listitem"><b>1996–2018</b><span>twenty-two years of taste</span></div>'
    '</div>',
    unsafe_allow_html=True,
)

# ---------- Discovery ----------
section_label("01", "Your next great watch", anchor="discover")
viewer = st.session_state.viewer
st.markdown(f'<h2 class="discovery-title">{html.escape(viewer) + ", what" if viewer else "What"} are you in the <em>mood</em> for?</h2>', unsafe_allow_html=True)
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

section_label("02", "Inspired by your favorites" if personalized else "What audiences love most")
st.subheader("Top picks for you" if personalized else "Popular movies")

ids = top_picks(model, selected, n=200 if genre and genre != "All films" else 10) if selected else popular_movies(model, n=200 if genre and genre != "All films" else 10)
if genre and genre != "All films":
    ids = [i for i, movie in zip(ids, movie_details(model, ids)) if genre in movie["genres"].split(", ")][:10]
if ids:
    show_movies(model, ids, "main")
else:
    st.info("No matches in this genre yet. Try All films or add a different favorite.")

with_results = [movie for movie in selected if similar[movie]]
for number, movie in enumerate(with_results[-3:], start=3):
    section_label(f"{number:02}", "Because you liked")
    st.subheader(f"Because you liked {options[movie]}")
    show_movies(model, similar[movie], str(movie))

st.markdown(
    '<footer><div class="footer-brand">frame<span class="brand-dot">.</span></div>'
    '<p class="footer-line">A good night starts with a great movie.</p>'
    '<small>Ratings from MovieLens · GroupLens (Harper &amp; Konstan, 2015), collected 1996–2018.<br>'
    'An independent discovery project. Not a streaming service.</small></footer>',
    unsafe_allow_html=True,
)
