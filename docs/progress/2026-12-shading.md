# The shade between the muscles

Where muscles meet, the viewer showed dark, triangular smears: the shade was baked into the model with one value for each corner of its triangles, which lie farther apart than the lines between the muscles are wide. Now the viewer works it out for every picture ([Shading](../adr/viewer-shading.md)). It is fine at any distance, that of the pose shown, and without the dark prints that isolated muscles kept of the neighbours taken away. The shadow under the feet is closer and darker too.

| | 1.2.0 | Since |
|---|---|---|
| One value of the shade for | a corner of a triangle, 10 mm from the next | a pixel of the page |
| Triangles of the muscles with a jump in the shade by more than a quarter | 27 % | it goes by pixels, not by triangles |
| A picture close up, 1560 x 1080, on a fast graphics card (RTX 5070) | 0.7 ms | 1.3 ms |
| On a slow one (AMD, two units) | 9 ms | 25 ms, or 18 ms with a value for four pixels |

Where the graphics card does not keep up, the viewer takes the coarser one by itself, and the baked shade after that. The files are the same as before, and apps that show them as well. The jagged edges of some muscles, as along the breastbone, are the mesh's and stay.

![A shoulder close up, the back, and the back with the arms raised, in 1.2.0 with smears along the muscles, since then with fine lines and even surfaces](2026-12-shading.jpg)
