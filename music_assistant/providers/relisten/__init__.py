"""
Relisten.net Music Provider for Music Assistant.

This provider integrates with the Relisten.net API to provide access to live concert recordings.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, Sequence
from typing import TYPE_CHECKING, Any, Optional

import aiohttp
from aiohttp import ClientResponseError
from music_assistant_models.enums import (
    ContentType,
    MediaType,
    ProviderFeature,
    StreamType,
)
from music_assistant_models.media_items import (
    Album,
    AlbumType,
    Artist,
    AudioFormat,
    ItemMapping,
    MediaItemType,
    Playlist,
    ProviderMapping,
    Track,
    media_from_dict,
)
from music_assistant_models.streamdetails import StreamDetails

from music_assistant.models.errors import MediaNotFoundError
from music_assistant.models.music_provider import MusicProvider

if TYPE_CHECKING:
    from music_assistant_models.config_entries import (
        ConfigEntry,
        ConfigValueType,
        ProviderConfig,
    )
    from music_assistant_models.provider import ProviderManifest

    from music_assistant.mass import MusicAssistant
    from music_assistant.models import ProviderInstanceType


async def setup(
    mass: MusicAssistant, manifest: ProviderManifest, config: ProviderConfig
) -> ProviderInstanceType:
    """Initialize provider(instance) with given configuration."""
    return RelistenProvider(mass, manifest, config)


async def get_config_entries(
    mass: MusicAssistant,
    instance_id: str | None = None,
    action: str | None = None,
    values: dict[str, ConfigValueType] | None = None,
) -> tuple[ConfigEntry, ...]:
    """
    Return Config entries to setup this provider.

    This provider doesn't require any configuration.
    """
    return ()


class RelistenProvider(MusicProvider):
    """Music Provider for Relisten.net service."""

    _base_url = "https://api.relisten.net/api/v2"
    _artwork_base_url = "https://api.relisten.net/api/v2/artists/{artist_id}/art"

    def __init__(self, *args, **kwargs):
        """Initialize the Relisten provider."""
        super().__init__(*args, **kwargs)
        self._http_session: aiohttp.ClientSession | None = None
        self._logger = logging.getLogger(__name__)

    async def _get_http_session(self) -> aiohttp.ClientSession:
        """Get or create the aiohttp client session."""
        if self._http_session is None or self._http_session.closed:
            self._http_session = aiohttp.ClientSession(
                headers={
                    "User-Agent": "Music-Assistant/1.0",
                    "Accept": "application/json",
                }
            )
        return self._http_session

    async def _get(self, endpoint: str, **kwargs) -> dict:
        """Make a GET request to the Relisten API."""
        url = f"{self._base_url}/{endpoint.lstrip('/')}"
        session = await self._get_http_session()

        try:
            self._logger.debug("Fetching %s with params: %s", url, kwargs.get("params"))
            async with session.get(url, **kwargs) as response:
                response.raise_for_status()
                return await response.json()
        except ClientResponseError as err:
            if err.status == 404:
                self._logger.debug("Resource not found: %s", url)
                raise MediaNotFoundError(f"Resource not found: {url}") from err
            self._logger.error("Error fetching %s: %s", url, str(err))
            raise
        except Exception as err:
            self._logger.exception("Unexpected error in _get: %s", str(err))
            raise

    @property
    def supported_features(self) -> set[ProviderFeature]:
        """Return the features supported by this Provider."""
        return {
            ProviderFeature.SEARCH,
            ProviderFeature.BROWSE,
            ProviderFeature.ARTIST_ALBUMS,
            ProviderFeature.ARTIST_TOPTRACKS,
        }

    async def search(
        self,
        search_query: str,
        media_types: list[MediaType],
        limit: int = 5,
    ) -> SearchResults:
        """
        Perform search on Relisten.net.

        Args:
            search_query: Search query.
            media_types: A list of media types to search for.
            limit: Maximum number of items to return.

        Returns:
            Search results.
        """
        results = SearchResults()

        if MediaType.ARTIST in media_types:
            # Search for artists on Relisten
            artists = await self._search_artists(search_query, limit)
            results.artists = artists[:limit]

        # TODO: Implement search for other media types (albums, tracks)

        return results

    async def _search_artists(self, query: str, limit: int) -> list[Artist]:
        """Search for artists on Relisten."""
        try:
            data = await self._get("search/all", params={"q": query})
            artists = []

            # Relisten returns results in a nested structure
            for result in data.get("results", []):
                if result["source"] == "artists":
                    for artist_data in result.get("data", []):
                        artist = Artist(
                            item_id=str(artist_data["id"]),
                            provider=self.domain,
                            name=artist_data["name"],
                            provider_mappings={
                                ProviderMapping(
                                    item_id=str(artist_data["id"]),
                                    provider_domain=self.domain,
                                    provider_instance=self.instance_id,
                                    url=f"https://relisten.net{artist_data['url']}"
                                    if artist_data.get("url")
                                    else None,
                                )
                            },
                        )
                        artists.append(artist)
                        if len(artists) >= limit:
                            return artists
            return artists

        except Exception as err:
            self._logger.error("Error searching for artists: %s", str(err), exc_info=err)
            return []

    async def get_artist(self, prov_artist_id: str) -> Artist:
        """Get full artist details by ID."""
        try:
            artist_data = await self._get(f"artists/{prov_artist_id}")

            # Get artist's top tracks
            top_tracks = []
            try:
                tracks_data = await self._get(f"artists/{prov_artist_id}/top-tracks")
                top_tracks = [
                    Track(
                        item_id=str(track["id"]),
                        provider=self.domain,
                        name=track["title"],
                        duration=track.get("duration"),
                        provider_mappings={
                            ProviderMapping(
                                item_id=str(track["id"]),
                                provider_domain=self.domain,
                                provider_instance=self.instance_id,
                            )
                        },
                    )
                    for track in tracks_data.get("tracks", [])[:10]  # Limit to top 10 tracks
                ]
            except Exception as track_err:
                self._logger.debug("Could not fetch top tracks: %s", str(track_err))

            # Create artist object
            artist = Artist(
                item_id=prov_artist_id,
                provider=self.domain,
                name=artist_data["name"],
                provider_mappings={
                    ProviderMapping(
                        item_id=prov_artist_id,
                        provider_domain=self.domain,
                        provider_instance=self.instance_id,
                        url=f"https://relisten.net{artist_data['url']}"
                        if artist_data.get("url")
                        else None,
                    )
                },
                metadata={
                    "description": artist_data.get("description"),
                    "genres": artist_data.get("genres", []),
                },
            )

            # Add top tracks to artist
            if top_tracks:
                artist.metadata["top_tracks"] = top_tracks

            return artist

        except Exception as err:
            self._logger.error(
                "Error getting artist %s: %s", prov_artist_id, str(err), exc_info=err
            )
            raise MediaNotFoundError(f"Artist {prov_artist_id} not found") from err

    async def get_artist_albums(self, prov_artist_id: str) -> list[Album]:
        """Get all albums for the given artist."""
        try:
            # In Relisten, 'albums' are actually shows/years
            years_data = await self._get(f"artists/{prov_artist_id}/years")
            albums = []

            for year_data in years_data:
                year = year_data["year"]
                # Get shows for this year
                shows_data = await self._get(f"artists/{prov_artist_id}/years/{year}")

                for show_data in shows_data.get("shows", []):
                    album_id = f"{prov_artist_id}_{show_data['id']}"
                    album = Album(
                        item_id=album_id,
                        provider=self.domain,
                        name=f"{show_data['display_date']} - {show_data['venue']['name']}",
                        artists=[],  # Will be added later
                        provider_mappings={
                            ProviderMapping(
                                item_id=album_id,
                                provider_domain=self.domain,
                                provider_instance=self.instance_id,
                                url=f"https://relisten.net{show_data['url']}"
                                if show_data.get("url")
                                else None,
                            )
                        },
                        album_type=AlbumType.UNKNOWN,
                        year=year,
                        metadata={
                            "venue": show_data.get("venue", {}).get("name"),
                            "location": show_data.get("venue", {}).get("location"),
                            "date": show_data.get("display_date"),
                        },
                    )
                    albums.append(album)

            return albums

        except Exception as err:
            self._logger.error(
                "Error getting albums for artist %s: %s", prov_artist_id, str(err), exc_info=err
            )
            return []

    async def get_album(self, prov_album_id: str) -> Album:
        """Get full album details by ID."""
        try:
            # Our album ID is in format "artist_id_show_id"
            artist_id, show_id = prov_album_id.split("_", 1)

            # Get show details
            show_data = await self._get(f"artists/{artist_id}/shows/{show_id}")

            # Get artist details for the album artist
            artist_data = await self._get(f"artists/{artist_id}")

            # Create album object
            album = Album(
                item_id=prov_album_id,
                provider=self.domain,
                name=f"{show_data['display_date']} - {show_data['venue']['name']}",
                artists=[
                    Artist(
                        item_id=artist_id,
                        provider=self.domain,
                        name=artist_data["name"],
                        provider_mappings={
                            ProviderMapping(
                                item_id=artist_id,
                                provider_domain=self.domain,
                                provider_instance=self.instance_id,
                            )
                        },
                    )
                ],
                provider_mappings={
                    ProviderMapping(
                        item_id=prov_album_id,
                        provider_domain=self.domain,
                        provider_instance=self.instance_id,
                        url=f"https://relisten.net{show_data['url']}"
                        if show_data.get("url")
                        else None,
                    )
                },
                album_type=AlbumType.UNKNOWN,
                year=int(show_data["display_date"].split("-")[0])
                if show_data.get("display_date")
                else None,
                metadata={
                    "venue": show_data.get("venue", {}).get("name"),
                    "location": show_data.get("venue", {}).get("location"),
                    "date": show_data.get("display_date"),
                    "source_count": show_data.get("source_count", 0),
                },
            )

            # Add tracks to the album
            album.tracks = await self.get_album_tracks(prov_album_id)

            return album

        except Exception as err:
            self._logger.error("Error getting album %s: %s", prov_album_id, str(err), exc_info=err)
            raise MediaNotFoundError(f"Album {prov_album_id} not found") from err

    async def get_track(self, prov_track_id: str) -> Track:
        """Get full track details by ID."""
        try:
            # Our track ID is in format "artist_id_track_id"
            artist_id, track_id = prov_track_id.split("_", 1)

            # First, get the track details
            track_data = await self._get(f"artists/{artist_id}/tracks/{track_id}")

            # Get the show details for this track
            show_id = track_data["show_id"]
            show_data = await self._get(f"artists/{artist_id}/shows/{show_id}")

            # Find the specific source and track in the show data
            track_in_show = None
            source_in_show = None
            for source in show_data.get("sources", []):
                for track_in_source in source.get("tracks", []):
                    if str(track_in_source["id"]) == track_id:
                        track_in_show = track_in_source
                        source_in_show = source
                        break
                if track_in_show:
                    break

            if not track_in_show or not source_in_show:
                raise MediaNotFoundError(f"Track {track_id} not found in show {show_id}")

            # Create track object
            track = Track(
                item_id=prov_track_id,
                provider=self.domain,
                name=track_in_show["title"],
                duration=track_in_show.get("duration"),
                artists=[
                    Artist(
                        item_id=artist_id,
                        provider=self.domain,
                        name=show_data["artist"]["name"],
                        provider_mappings={
                            ProviderMapping(
                                item_id=artist_id,
                                provider_domain=self.domain,
                                provider_instance=self.instance_id,
                            )
                        },
                    )
                ],
                album=Album(
                    item_id=f"{artist_id}_{show_id}",
                    provider=self.domain,
                    name=f"{show_data['display_date']} - {show_data['venue']['name']}",
                    provider_mappings={
                        ProviderMapping(
                            item_id=f"{artist_id}_{show_id}",
                            provider_domain=self.domain,
                            provider_instance=self.instance_id,
                        )
                    },
                ),
                provider_mappings={
                    ProviderMapping(
                        item_id=prov_track_id,
                        provider_domain=self.domain,
                        provider_instance=self.instance_id,
                        audio_format=AudioFormat(
                            content_type=ContentType.try_parse("audio/mp3"),
                        ),
                        available=track_in_show.get("mp3") is not None,
                        url=f"https://relisten.net{track_data['url']}"
                        if track_data.get("url")
                        else None,
                    )
                },
                disc_number=source_in_show.get("position", 1),
                track_number=track_in_show.get("position"),
                metadata={
                    "set": source_in_show.get("name"),
                    "taper": source_in_show.get("taper"),
                    "transferrer": source_in_show.get("transferrer"),
                    "source": source_in_show.get("source"),
                    "show_date": show_data.get("display_date"),
                    "venue": show_data.get("venue", {}).get("name"),
                    "location": show_data.get("venue", {}).get("location"),
                },
            )

            return track

        except Exception as err:
            self._logger.error("Error getting track %s: %s", prov_track_id, str(err), exc_info=err)
            raise MediaNotFoundError(f"Track {prov_track_id} not found") from err

    async def get_album_tracks(self, prov_album_id: str) -> list[Track]:
        """Get all tracks for the given album."""
        try:
            # Our album ID is in format "artist_id_show_id"
            artist_id, show_id = prov_album_id.split("_", 1)

            # Get show details which includes the tracks
            show_data = await self._get(f"artists/{artist_id}/shows/{show_id}")

            tracks = []
            for source in show_data.get("sources", []):
                for track_data in source.get("tracks", []):
                    track_id = f"{artist_id}_{track_data['id']}"
                    track = Track(
                        item_id=track_id,
                        provider=self.domain,
                        name=track_data["title"],
                        duration=track_data.get("duration"),
                        artists=[
                            Artist(
                                item_id=artist_id,
                                provider=self.domain,
                                name=show_data["artist"]["name"],
                                provider_mappings={
                                    ProviderMapping(
                                        item_id=artist_id,
                                        provider_domain=self.domain,
                                        provider_instance=self.instance_id,
                                    )
                                },
                            )
                        ],
                        provider_mappings={
                            ProviderMapping(
                                item_id=track_id,
                                provider_domain=self.domain,
                                provider_instance=self.instance_id,
                                audio_format=AudioFormat(
                                    content_type=ContentType.try_parse("audio/mp3"),
                                ),
                                available=track_data.get("mp3") is not None,
                            )
                        },
                        disc_number=source.get("position", 1),
                        track_number=track_data.get("position"),
                        metadata={
                            "set": source.get("name"),
                            "taper": source.get("taper"),
                            "transferrer": source.get("transferrer"),
                            "source": source.get("source"),
                        },
                    )
                    tracks.append(track)

            return tracks

        except Exception as err:
            self._logger.error(
                "Error getting tracks for album %s: %s", prov_album_id, str(err), exc_info=err
            )
            return []

    async def get_audio_stream(
        self, streamdetails: StreamDetails, seek_position: int = 0
    ) -> AsyncGenerator[bytes, None]:
        """Get audio stream for the given streamdetails."""
        try:
            # Get the track ID from the stream details
            track_id = streamdetails.item_id
            artist_id, track_id = track_id.split("_", 1)

            # Get the track details to get the MP3 URL
            track_data = await self._get(f"artists/{artist_id}/tracks/{track_id}")

            if not track_data.get("mp3"):
                raise MediaNotFoundError("No audio available for this track")

            # Get the MP3 URL
            mp3_url = track_data["mp3"]

            # Set up the HTTP client
            session = await self._get_http_session()

            # Set up headers for range requests if seeking
            headers = {}
            if seek_position:
                headers["Range"] = f"bytes={seek_position}-"

            # Stream the audio
            async with session.get(mp3_url, headers=headers) as response:
                response.raise_for_status()

                # Stream the audio in chunks
                async for chunk in response.content.iter_chunked(4096):
                    yield chunk

        except Exception as err:
            self._logger.error(
                "Error streaming audio for %s: %s", streamdetails.item_id, str(err), exc_info=err
            )
            raise

    @property
    def is_streaming_provider(self) -> bool:
        """Return True if the provider is a streaming provider."""
        return True
