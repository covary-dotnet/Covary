#!/bin/sh
# Cuts a release: makes the branch release/0.1 from main, and opens a pull request that sets main to 0.2.0.
# From your own computer, whatever is checked out: sh .github/cut-release.sh 0.1
# It is no workflow, because GitHub would then have to let every workflow open and approve pull requests.
# Stop all merging first, and merge its pull request before you go on. Until then, main still has the version 0.1.0.
set -eu

repository=covary-dotnet/Covary
props=src/Directory.Build.props

stop() {
    echo "Stopped, and nothing on GitHub has changed. $1" >&2
    exit 1
}

release=$*
echo "$release" | grep -qE '^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$' || stop "Give two numbers, such as 0.1"
next=${release%.*}.$((${release#*.} + 1)).0
branch=chore/version-$next

# Both names in full, or a tag with the name main or origin/main would be taken for the branch
git fetch --quiet origin +refs/heads/main:refs/remotes/origin/main || stop "git fetch failed, for the reason above"
commit=$(git rev-parse --verify refs/remotes/origin/main) || stop "git does not know origin/main"
version=$(git show "$commit:$props" | sed -n 's:.*<Version>\(.*\)</Version>.*:\1:p')
[ "$version" = "$release.0" ] || stop "main has the version $version, and release/$release needs $release.0"

there=$(git ls-remote origin "refs/heads/release/$release" "refs/heads/$branch" "refs/tags/v$release.*") ||
    stop "git could not read which branches GitHub has, for the reason above"
[ -z "$there" ] || stop "GitHub already has: $(echo "$there" | cut -f2)"

# all of CI and not only the check test, as that one is for Linux alone
checks=$(gh run list --repo $repository --workflow ci.yml --branch main --event push --commit "$commit" --limit 1 \
    --json status,conclusion,url --jq '.[] | "\(.status) \(.conclusion) \(.url)"') ||
    stop "gh could not read the result of CI, for the reason above"
case $checks in
    "completed success "*) ;;
    *) stop "CI has not passed on main at $commit: ${checks:-it has not run}" ;;
esac

# CI leaves the library out when only the site changed, so the newest commit can pass on a library that failed before.
# This looks for a run on the very same library, in which everything passed and only the site may have been left out
runs=$(gh run list --repo $repository --workflow ci.yml --branch main --event push --limit 50 \
    --json databaseId,headSha --jq '.[] | "\(.databaseId):\(.headSha)"') ||
    stop "gh could not read the last runs of CI, for the reason above"
tested=false
for run in $runs; do
    git diff --quiet "${run#*:}" "$commit" -- :/ ':(top,exclude)site' ':(top,exclude)content' || continue
    tested=$(gh run view "${run%:*}" --repo $repository --json jobs --jq '
        any(.jobs[]; .name == "packages" and .conclusion == "success") and
        all(.jobs[] | select(.name != "site" and .name != "publish-site"); .conclusion == "success")') ||
        stop "gh could not read the jobs of the run ${run%:*}, for the reason above"
    if [ "$tested" = true ]; then break; fi
done
[ "$tested" = true ] || stop "The newest commit changed only the site, and CI has not passed on the library before it"

# nobody can delete a branch that begins with release/, so a wrong one stays
git log -1 --format="release/$release will begin at %h, %s (%cr)" "$commit"
printf 'Nothing may be merged into main from now on. Type %s to go on: ' "$release"
read -r answer || answer=
[ "$answer" = "$release" ] || stop "You typed '$answer'"

# in a folder of its own, so that the one you work in stays as it is
folder=$(mktemp -d)
git worktree add --quiet --detach "$folder" "$commit" || stop "git could not make a second folder, $folder"
trap 'git worktree remove --force "$folder"' EXIT
sed "s:<Version>$version</Version>:<Version>$next</Version>:" "$folder/$props" > "$folder/$props.new"
mv "$folder/$props.new" "$folder/$props"
git -C "$folder" commit --quiet --message "Set the version of main to $next" -- $props ||
    stop "git could not commit the new version of main, for the reason above"

# no-follow-tags: a tag v0.1.0 on this computer would go along with some settings of git, and start the release
# atomic: GitHub takes both branches or neither. An empty lease: only if neither is there yet
git push --quiet --atomic --no-follow-tags \
    --force-with-lease="refs/heads/release/$release:" --force-with-lease="refs/heads/$branch:" \
    origin "$commit:refs/heads/release/$release" "$(git -C "$folder" rev-parse HEAD):refs/heads/$branch" || {
    echo "The push failed, for the reason above. If GitHub refused it, nothing has changed there. If the connection" >&2
    echo "broke, run this again: it stops if the branches are there" >&2
    exit 1
}

gh pr create --repo $repository --base main --head "$branch" --title "Set the version of main to $next" \
    --body "release/$release was made from main at $commit." || {
    echo "Both branches are there, and only the pull request from $branch into main is missing." >&2
    echo "Open it by hand, and merge it before anything else" >&2
    exit 1
}
echo "Merge this pull request now, and then go on with the others. Until it is in, main still has the version $version"
