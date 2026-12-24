#!/bin/sh

cmds=$(tr -d '\r\n' | awk '{
  if (!match($0, /"command"[ \t]*:[ \t]*"([^"\\]|\\.)*"/)) exit
  s = substr($0, RSTART, RLENGTH)
  sub(/^"command"[ \t]*:[ \t]*"/, "", s); sub(/"$/, "", s)
  gsub(/\\n/, "\n", s); gsub(/\\t/, " ", s); gsub(/\\"/, "\"", s); gsub(/\\\\/, "\\", s)
  n = split(s, L, "\n"); out = ""; q = ""; nd = 0; hd = 0; arith = 0
  for (i = 1; i <= n; i++) {
    line = L[i]
    if (q == "" && nd > 0) {
      t = line; sub(/^[ \t]+/, "", t)
      if (t == D[hd]) { hd++; if (hd > nd) { nd = 0; hd = 0 } }
      continue
    }
    o = ""; len = length(line); j = 1
    while (j <= len) {
      c = substr(line, j, 1)
      if (q == "\047") { if (c == "\047") { q = ""; o = o c }; j++; continue }
      if (q == "\"") {
        if (c == "\\") { j += 2; continue }
        if (c == "\"") { q = ""; o = o c }
        j++; continue
      }
      if (c == "\\") { o = o substr(line, j, 2); j += 2; continue }
      if (c == "\047" || c == "\"") { q = c; o = o c; j++; continue }
      if (c == "#" && (j == 1 || substr(line, j - 1, 1) ~ /[ \t;&|(]/)) break
      if (substr(line, j, 3) == "<<<") { o = o "<<<"; j += 3; continue }
      two = substr(line, j, 2)
      if (two == "((") { arith++; o = o two; j += 2; continue }
      if (two == "))" && arith > 0) { arith--; o = o two; j += 2; continue }
      if (two == "<<" && arith == 0) {
        k = j + 2
        if (substr(line, k, 1) == "-") k++
        while (substr(line, k, 1) ~ /[ \t]/) k++
        dq = substr(line, k, 1); d = ""
        if (dq == "\047" || dq == "\"") {
          e = index(substr(line, k + 1), dq)
          if (e > 0) { d = substr(line, k + 1, e - 1); k += e + 1 }
        } else {
          while (k <= len && substr(line, k, 1) !~ /[ \t;&|()<>]/) { d = d substr(line, k, 1); k++ }
          gsub(/\\/, "", d)
        }
        if (d != "") { nd++; D[nd] = d; if (hd == 0) hd = 1 }
        o = o "<<"; j = k; continue
      }
      o = o c; j++
    }
    out = out o "\n"
  }
  print out
}' | tr ';|&(){}' '[\n*]')

block() {
  echo "止めました：$1。取り消せない操作なので、別の書き方で回り道をせず、何をなぜしたいかをユーザーに伝えて判断してもらってください。" >&2
  exit 2
}

on_default_branch() {
  b=$(git ${dir:+-C "$dir"} symbolic-ref --short HEAD 2>/dev/null)
  [ "$b" = main ] || [ "$b" = master ]
}

tab=$(printf '\t')

printf '%s\n' "$cmds" | {
set -f
while IFS= read -r seg; do
  set --
  rest=$seg
  while [ -n "$rest" ]; do
    IFS=" $tab" read -r word rest <<EOF
$rest
EOF
    [ -n "$word" ] && set -- "$@" "$word"
  done
  [ $# -gt 0 ] || continue
  case $1 in
    gh|gh.exe)
      [ "$2" = repo ] && [ "$3" = delete ] && block "リポジトリの削除（gh repo delete）"
      continue ;;
    git|git.exe) shift ;;
    *) continue ;;
  esac
  dir=
  while [ $# -gt 0 ]; do
    case $1 in
      -C) dir=$2; shift 2 ;;
      -c) shift 2 ;;
      -*) shift ;;
      *) break ;;
    esac
  done
  sub=$1; [ $# -gt 0 ] && shift
  case $sub in
    push)
      npos=0; refspec=; tags_only=
      for a in "$@"; do
        case $a in
          --force|--force-with-lease*|--force-if-includes|--mirror) block "強制 push（git push $a）" ;;
          --tags) tags_only=1 ;;
          --*) ;;
          -*f*) block "強制 push（git push $a）" ;;
          -*) ;;
          +*) block "強制 push（git push $a）" ;;
          *) npos=$((npos + 1)); [ $npos -ge 2 ] && refspec="$refspec $a" ;;
        esac
      done
      if [ -z "$refspec" ] && [ -z "$tags_only" ]; then
        on_default_branch && block "既定ブランチ（main）からの push"
      fi
      for r in $refspec; do
        dst=${r##*:}; dst=${dst#refs/heads/}
        case $dst in
          main|master) block "既定ブランチへの直接の push（$r）" ;;
          HEAD) on_default_branch && block "既定ブランチ（main）からの push" ;;
        esac
      done ;;
    reset)
      for a in "$@"; do [ "$a" = --hard ] && block "git reset --hard"; done ;;
    clean)
      dry=; force=
      for a in "$@"; do
        case $a in
          --dry-run) dry=1 ;;
          --force) force=1 ;;
          --*) ;;
          -*n*) dry=1 ;;
        esac
        case $a in --*) ;; -*f*) force=1 ;; esac
      done
      [ -n "$force" ] && [ -z "$dry" ] && block "git clean -f（追跡していないファイルの削除）" ;;
    checkout|restore)
      staged_only=
      if [ "$sub" = restore ]; then
        st=; wt=
        for a in "$@"; do
          case $a in --staged|-S) st=1 ;; --worktree|-W) wt=1 ;; esac
        done
        [ -n "$st" ] && [ -z "$wt" ] && staged_only=1
      fi
      [ -n "$staged_only" ] && continue
      for a in "$@"; do
        case $a in
          .|./|:/|:/.|'*') block "作業中の変更をまとめて捨てる操作（git $sub $a）" ;;
          -f|--force) [ "$sub" = checkout ] && block "作業中の変更を捨てる切り替え（git checkout $a）" ;;
        esac
      done ;;
    switch)
      for a in "$@"; do
        case $a in
          -f|--force|--discard-changes) block "作業中の変更を捨てる切り替え（git switch $a）" ;;
        esac
      done ;;
    stash)
      [ "$1" = clear ] && block "git stash clear（退避した変更をすべて消す）" ;;
  esac
done
exit 0
}
exit $?
