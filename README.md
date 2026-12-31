# Morrowind Ambient Breaks

Turn Morrowind's original music into a varied, atmospheric listening experience. This Python script splits each source track into random 15–30 second excerpts, then lets each excerpt dissolve into a long, slowly evolving ambient tail made from the same music. Fading echoes and occasional distant fragments add variety between pieces.

The project was designed to remix 8 original tracks into around 68 new listening tracks. The exact output count depends on the lengths of the input MP3s and the selected slice limits.

## Requirements

- Python 3.8+
- NumPy (`pip install numpy`)
- [FFmpeg](https://ffmpeg.org/) available on your `PATH`
- Your own Morrowind music files in MP3 format

## Usage

Keep the original game music in its own folder. The script reads the originals without modifying them and writes the remixes to a separate output folder:

```bash
python morrowind_ambient_breaks.py "/path/to/Morrowind/Data Files/Music/Explore" out/Explore
```

Run it for each music folder you want to remix. Each source track is split into consecutive excerpts of randomized length between 15 and 30 seconds; any final remainder shorter than 15 seconds is discarded. Every excerpt becomes a separate MP3 with a long ambient tail.

For a quick test, limit output to one excerpt per source track and use a repeatable random seed:

```bash
python morrowind_ambient_breaks.py "/path/to/Music/Explore" out/test --limit 1 --seed 42
```

Use `--help` to see the available options for slice length, fades, ambience, echoes, EQ, bitrate, and more. The default ambient tail is randomized between 2 and 8 minutes.

## Notes

- Input and output folders must be different.
- The script processes MP3 files directly inside the input folder (not subfolders).
- Original game audio is not included; provide files from your own installation.
