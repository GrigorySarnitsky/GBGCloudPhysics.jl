# Development tips

On this page, we provide tips and guidelines for developing `GBGCloudPhysics.jl`.

## General points

Aim for a code that is self-explanatory without comments. For that

* Prefer full, descriptive names, especially in the public API, see [Naming and Unicode](##Naming and Unicode). 
* Divide the code:  short and focused functions and modules.
* Write expressive, compact code that .
* Avoid side-effects and mutability. Familiarity with functional programming helps a lot.
* Docstrings, t

## Naming and Unicode

**General naming**

* Functions, constants and variables: `lowercase` or `lowercase_with_underscores`.
* Types and modules: `CamelCase`.

## Docstrings

Docstrings

## Markdown tips

## Working with GitHub

The general workflow is the following, from the root of your repo

* Pull to syncronize with what other people did
```console
git pull
```
* Add all the changes you made, make a commit with your comment and push the changes to GitHub:
```console
git add -A && git commit -m "Update documentation" && git push
```

If you are updating the documentation, it might be usefull fitst to see that it compiles fine. From the root
```console
julia docs/make.jl
```

## Performance

But basically there is one rule: do not use global variables. All the arguments to the 