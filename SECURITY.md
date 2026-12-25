# Security

## Report a problem

Please do not open a public issue for something that others could misuse. Use **Security → Report a vulnerability** on GitHub if it is offered there. Otherwise open an issue that only asks for a private contact, without details.

Fixes go into the latest version. Older ones get none.

## What the renderer promises

Edits, LUT files and images can come from strangers. They may lead to an error or a strange picture, but never to the end of the program, to unlimited memory, or to code that runs.

- **Photos:** width and height have to fit the data, and are not 0.
- **LUT files:** sizes from 2 to 256 and only finite numbers. Memory is used for data that is there, not for the size that a file claims. XML has at most 100 levels.
- **Edits:** values that are no numbers are ignored or replaced. The radius for sharpening is at most 100 pixels.

`quickfix-renderer/tests/hostile_input.rs` checks this. Whoever adds a setting adds it there too, if its value decides about memory or time.

It is up to the application to limit the number of pixels, strokes and points before it calls the renderer.

## How releases are made

The job that builds the package has no rights in this repository. The job that publishes it runs no code of other packages. All actions are pinned to a commit.
